"""Render an exact current RAW at a safety checkpoint or on the frozen development panel."""
import argparse
import ctypes
import gc
import inspect
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys

from run_arm import CONFIRMATION, PLAN_SHA, record
from train import CAPS, QUARTERS, checked, durable, read


def render(session, native, owner, raw, case, text, voice, seed, arm, out, official):
    import numpy as np
    import torch
    from voxcpm2_native.finished_audio import AudioOutput
    from voxcpm2_native.frame_strength import eos_patch_schedule

    name = case + "-" + arm
    request = dict(target_text=text, prompt_text="", prompt_wav_path="", reference_wav_path=voice,
                   min_len=2, max_len=2000, inference_timesteps=10, cfg_value=2., retry_badcase=False,
                   retry_badcase_max_times=1, retry_badcase_ratio_threshold=6., trim_silence_vad=False)
    base_gains = [0.75]*6 + [0.80]*6 + [0.70]*6 + [0.75]
    schedule = {"early": base_gains, "half": [v/2 for v in base_gains], "zero": [0.0]}.get(arm)
    strength = {"early":0.75, "half":0.375, "constant":0.75, "off":0.0, "second-off":0.0, "zero":0.0}[arm]
    claim = dict(case=case,raw=raw,arm=arm,seed=seed,request=request)
    durable(out,name+".claim.json",claim)
    model=native.model
    count=len(model.text_tokenizer(text))
    cap=min(int(count*6.+10),2000)
    stops=[]

    def stop_hook(module, inputs, value):
        flag=int(value.argmax(dim=-1)[0].detach().cpu().item())
        if flag not in (0,1):
            raise ValueError("invalid original native stop decision")
        stops.append(flag)
        owner.check()

    hook=model.stop_head.register_forward_hook(stop_hook)
    py_state,np_state=random.getstate(),np.random.get_state()
    try:
        with session._observation(seed,dict(native_profile="official-EOS",request=request)):
            context=eos_patch_schedule(native,schedule) if schedule is not None else native.network.scaled(strength)
            with context as applied:
                waveform=model.generate(**request)
        owner.check()
    finally:
        hook.remove()
        random.setstate(py_state)
        np.random.set_state(np_state)
    eos=bool(len(stops)-1>request["min_len"] and stops[-1]==1)
    if not (0<len(stops)<=cap and (eos or len(stops)==cap)):
        raise ValueError("unexpected native generation termination")
    if not (waveform.dtype==torch.float32 and waveform.ndim==2 and waveform.shape[0]==1 and
            waveform.shape[-1]==len(stops)*model.patch_size*model._decode_chunk_size and torch.isfinite(waveform).all()):
        raise ValueError("invalid native mono FLOAT waveform")
    gains=list(applied) if schedule is not None else [strength]*len(stops)
    if len(gains)!=len(stops):
        raise ValueError("native strengths do not cover every patch")
    path=out/(name+".wav")
    meta=dict(case_id=case,selection="raw",weight_EMA=None,original_artifact=raw,seed=seed,
        samples=waveform.shape[-1],generated_patches=len(stops),sample_rate=48000,strength=strength,
        effective_patch_strengths=gains,native_EOS=eos,cap_reached=not eos,native_stop_flags=stops,request=request,
        source_profile="current-PG0111-native-EOS",model_identity=native.model_identity,
        actual_execution_source=record(__file__),actual_official_model_source=official)
    AudioOutput(waveform.detach().cpu(),meta).save(path)
    row=dict(case_id=case,arm=arm,source_RAW=raw,seed=seed,output=record(path),native=record(str(path)+".native.json"),
             samples=meta["samples"],generated_patches=len(stops),native_EOS=eos,cap_reached=not eos)
    for asset in (row["output"], row["native"]):
        with checked(asset).open("rb") as stream:
            os.fsync(stream.fileno())
    durable(out,name+".result.json",row)
    del waveform
    gc.collect()
    torch.cuda.empty_cache()
    return row


def worker(out):
    import torch
    from current_owner import owned
    from particle_sliders.inference import open_inference
    from voxcpm2_native.factory import INFERENCE, WaveResponse

    plan=read(out/"service-plan.json")
    raw=plan["raw"]
    checked(raw)
    panel=read(checked(plan["panel"]))
    voices=read(checked(plan["voices"]))
    frozen=read(checked(plan["frozen_voices"]))
    for name in frozen["voices"]:
        assert frozen["voices"][name]["sha256"]==voices[name]["sha256"]
        checked(voices[name])
    cases=[(i, speaker) for i in range(8) for speaker in ("bundled","design-a")]
    if plan["phase"]=="check":
        cases=[(0,"bundled"),(1,"design-a")]
    arms=plan["arms"]
    reuse={}
    if plan.get("check_controls"):
        for row in read(checked(plan["check_controls"]))["outputs"]:
            assert row["source_RAW"]==raw
            checked(row["output"])
            side=read(checked(row["native"]))
            assert side["original_artifact"]==raw and side["selection"]=="raw" and side["weight_EMA"] is None
            reuse[row["case_id"],row["arm"]]=row
    rows=[]
    with owned(out,plan) as owner, open_inference(raw["path"],options=plan["native_options"],backend=INFERENCE,
            operation="render",output_type="audio",native_request=dict(text=panel["development"][0],reference_wav=voices["bundled"]["path"],
            frames=4,euler_steps=10)) as session:
        response=session.binding.response.__self__
        assert session.selection=="raw" and type(response) is WaveResponse
        native=response.runtime
        assert all(p.device==torch.device("cuda:0") and not p.requires_grad for p in native.model.parameters())
        assert native.model.config.dtype=="bfloat16" and next(native.model.audio_vae.decoder.parameters()).dtype==torch.float32
        official=record(inspect.getfile(type(native.model)))
        assert official["sha256"]==plan["official_model_source"]["sha256"]
        for index,speaker in cases:
            case=f"dev-{index+1:02}-{speaker}"
            for arm in arms:
                seed=1431 if arm=="second-off" else 431
                row=reuse.get((case,arm))
                for attempt in plan.get("reuse", []):
                    old=Path(attempt)/(case+"-"+arm+".result.json")
                    if old.exists():
                        previous=read(old)
                        if row and row["output"]!=previous["output"]:
                            raise ValueError("competing sealed observations")
                        row=previous
                    elif any(old.with_name(case+"-"+arm+suffix).exists() for suffix in (".claim.json",".wav",".wav.native.json")):
                        raise ValueError("unfinished native observation requires reconciliation")
                if row:
                    checked(row["output"])
                    assert row["source_RAW"]==raw and row["arm"]==arm
                    side=read(checked(row["native"]))
                    assert row["seed"]==seed and side["request"]["reference_wav_path"]==voices[speaker]["path"]
                    assert side["request"]["target_text"]==panel["development"][index]
                else:
                    row=render(session,native,owner,raw,case,panel["development"][index],voices[speaker]["path"],seed,arm,out,official)
                rows.append(dict(row,speaker=speaker))
    durable(out,"controls.json",dict(outputs=rows,raw=raw,cohort=plan["cohort"],training_seed=plan["training_seed"],phase=plan["phase"],
                                      quarter=plan["step"],source_profile="current-PG0111-native-EOS"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("origin","lineage","archive","voices","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    parser.add_argument("--step",required=True,type=int,choices=QUARTERS)
    parser.add_argument("--phase",choices=("check","development"),required=True)
    parser.add_argument("--reuse",type=Path,action="append",default=[])
    parser.add_argument("--recover",type=Path,help="reconcile sealed observations from a reaped partial development render")
    parser.add_argument("--factors", nargs="*", choices=("half","constant"),
                        help="third development seed only; include factors that advance the stage-two screen")
    args=parser.parse_args()
    home=Path(__file__).resolve().parent
    base=read(args.origin/"service-plan.json")
    assert base["limits"]==CAPS
    cfg=read(args.origin/"config.json")
    if args.factors is not None and (args.phase!="development" or cfg["options"]["seed"]!=3 or len(set(args.factors))!=len(args.factors)):
        parser.error("--factors requires the third development seed and unique factor names")
    factors=["half","constant"] if args.factors is None else args.factors
    arms=["off","early"] if args.phase=="check" else [a for a in ("off","second-off","zero","half","early","constant")
                                                     if a in ("off","second-off","zero","early") or a in factors]
    lineage=args.lineage.resolve()
    assert not (lineage/"FAILED.json").exists()
    state=read(lineage/f"step-{args.step:04}.sealed.json")
    raw=state["raw"]
    checked(raw)
    training_dir=checked(state["full"]).parent
    train_result=read(training_dir/"result.json")
    assert train_result["raw"]==raw and train_result["full"]==state["full"] and train_result["completed_steps"]==args.step
    guard=read(training_dir/"guard-terminal.json")
    assert guard["returncode"]==0 and guard["reaped"] and not guard["resource_failure"]
    archive=args.archive/CONFIRMATION/"service-plan.json"
    assert record(archive)["sha256"]==PLAN_SHA
    prior=read(archive)
    guardian=prior["launch_guard"]
    checked(guardian)
    voice_terminal=read(args.voices/"guard-terminal.json")
    assert voice_terminal["returncode"]==0 and voice_terminal["reaped"]
    check_controls=None
    if args.phase=="development":
        assert args.step==64
        gate=read(lineage/"quarter-0064.json")
        assert gate["raw"]==raw and gate["verdict"]!="fail"
        check_controls=gate["controls"]
        checked(check_controls)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sources=[]
    for name in ("evaluate_current.py","current_owner.py","train.py","run_arm.py","probe.py"):
        shutil.copyfile(home/name,out/name)
        sources.append(record(out/name))
    files=dict(panel=record(home/"panels/panel.json"),frozen_voices=record(home/"panels/realized-speakers.json"),voices=record(args.voices/"voices.json"))
    plan=dict(limits=CAPS,python=base["python"],pythonpath=base["pythonpath"],gpu_uuids=base["gpu_uuids"],
              admission_seconds=900,worker=str(out/"evaluate_current.py"),sources=[guardian,*sources,*files.values()],
              raw=raw,cohort=cfg["cohort"],training_seed=cfg["options"]["seed"],phase=args.phase,step=args.step,arms=arms,
              check_controls=check_controls,native_options=prior["native_options"],official_model_source=prior["official_model_source"],**files)
    plan["reuse"]=[]
    if args.recover:
        from reconcile_render import reconciled
        assert args.phase=="development" and not args.reuse
        packet=reconciled(args.recover.resolve(),plan,home/"evaluate_current.py")
        durable(out,"reconciled-firsts.json",packet)
        plan["check_controls"]=record(out/"reconciled-firsts.json")
        plan["sources"].extend([record(home/"reconcile_render.py"),plan["check_controls"]])
    for earlier in args.reuse:
        old=read(earlier/"service-plan.json")
        closure=read(earlier/"guard-terminal.json")
        assert closure["reaped"]
        for key in ("raw","cohort","phase","step","training_seed","panel","frozen_voices","voices","native_options","official_model_source"):
            assert old[key]==plan[key]
        assert (earlier/"evaluate_current.py").read_bytes()==(out/"evaluate_current.py").read_bytes()
        plan["reuse"].append(str(earlier.resolve()))
    durable(out,"service-plan.json",plan)
    return subprocess.run(["flock","-n",str(lineage/"owner.lock"),"flock","-w","30",str(Path.home()/".cache/particle-sliders/gpu1.lock"),
             "timeout","-k","30","7050",sys.executable,guardian["path"],str(out)]).returncode


if __name__=="__main__":
    if len(sys.argv)==2 and Path(sys.argv[1],"admitted.json").is_file():
        ctypes.CDLL(None).prctl(1,signal.SIGKILL)
        worker(Path(sys.argv[1]))
    else:
        sys.exit(main())
