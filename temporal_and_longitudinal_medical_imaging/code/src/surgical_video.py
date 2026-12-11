# ==================== Presented by: Reza Saadatyar (2026) ======================
"""Authorised Cholec80 video/annotation route with optional genuinely paired gaze."""

from pathlib import Path
import numpy as np
import pandas as pd
from gaze_video import align_points

PHASES=("Preparation","CalotTriangleDissection","ClippingCutting",
        "GallbladderDissection","GallbladderPackaging","CleaningCoagulation",
        "GallbladderRetraction")

# =================== 01. Explicit Annotation Correspondence ==================
def read_annotations(phase_file,tool_file):
    phases=pd.read_csv(phase_file,sep="\t")
    tools=pd.read_csv(tool_file,sep="\t")
    phases.columns=phases.columns.str.strip()
    tools.columns=tools.columns.str.strip()
    if not {"Frame","Phase"}.issubset(phases.columns) or "Frame" not in tools:
        raise ValueError("Expected Cholec80 Frame/Phase and Frame/tool columns.")
    columns=[k for k in tools.columns if k!="Frame"]
    if not columns:
        raise ValueError("Missing tool-presence labels.")
    for tab in (phases,tools):
        index=pd.to_numeric(tab.Frame,errors="raise").to_numpy()
        if not np.isfinite(index).all() or not np.all(index==index.astype(int)) or (index<0).any() or (np.diff(index)<=0).any():
            raise ValueError("Frame identifiers must be unique, increasing non-negative integers.")
        tab["Frame"]=index.astype(int)
    paired=tools.merge(phases[["Frame","Phase"]],on="Frame",how="left",validate="one_to_one")
    mapping={k:i for i,k in enumerate(PHASES)}
    phase=paired.Phase.astype(str).str.strip().map(mapping)
    if phase.isna().any() or not np.isin(paired[columns].to_numpy(),[0,1]).all():
        raise ValueError("Unmatched phase frame or invalid tool presence.")
    return paired.Frame.to_numpy(),phase.to_numpy(np.int64),paired[columns].to_numpy(np.float32),columns

def check_procedures(records):
    table=pd.DataFrame(records)
    if table.procedure_id.duplicated().any() or set(table.split)!={"train","val","test"}:
        raise ValueError("Need unique procedures and three non-empty partitions.")
    if "patient_id" in table:
        if table.patient_id.isna().any() or (table.groupby("patient_id").split.nunique()>1).any():
            raise ValueError("Missing patient IDs or leakage across partitions.")

# ======================== 02. Private Clip Construction ======================
def prepare_cholec80(records,cache,size=96,length=32,max_clips=None):
    """Decode selected annotated frames once, before fixed non-overlapping clips.

    The source video is required to be constant-rate and frame indices refer to
    its original order. The private cache is not a publishable dataset.
    """
    import cv2
    check_procedures(records)
    if size<16 or length<2 or (max_clips is not None and max_clips<1):
        raise ValueError("Invalid clip configuration.")
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    clips=[]
    tool_columns=None
    for i,record in enumerate(records):
        indices,y,tool,columns=read_annotations(record["phase_annotations"],record["tool_annotations"])
        if tool_columns is None:
            tool_columns=columns
        elif tool_columns!=columns:
            raise ValueError("Tool-label column order differs between procedures.")
        if max_clips is not None:
            count=min(len(indices),max_clips*length)
            indices,y,tool=indices[:count],y[:count],tool[:count]
        if len(indices)<2:
            raise ValueError("Insufficient labelled frames in a procedure.")
        capture=cv2.VideoCapture(str(record["video"]))
        if not capture.isOpened():
            raise FileNotFoundError("Could not open authorised source video.")
        try:
            fps=float(capture.get(cv2.CAP_PROP_FPS))
            width=float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height=float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            expected=float(record.get("source_fps",25.))
            if not np.isfinite([fps,width,height,expected]).all() or min(fps,width,height,expected)<=0 or not np.isclose(fps,expected,rtol=1e-3):
                raise ValueError("Video FPS/geometry differs from the documented source.")
            times=indices/fps
            aux=np.full((len(indices),2),np.nan,np.float32)
            aux_valid=np.zeros(len(indices),bool)
            if record.get("gaze_csv"):
                # Only actual synchronised observations with verified calibration.
                if not record.get("gaze_source") or not record.get("gaze_calibration"):
                    raise ValueError("Genuine gaze provenance and spatial calibration required.")
                trace=pd.read_csv(record["gaze_csv"])
                points=trace[["x_pixel","y_pixel"]].to_numpy(float)
                points=(points+.5)*np.array([size/width,size/height])-.5
                aligned,m,_=align_points(times,trace["time_s"].to_numpy(),points,
                    float(record["gaze_offset_s"]),float(record["gaze_clock_scale"]),
                    float(record["gaze_tolerance_s"]),causal=True)
                m &= ((aligned>=0)&(aligned<=size-1)).all(1)
                aux[m]=aligned[m]; aux_valid=m
            # No Cholec80 box, pose or landmark reference is inferred from tool presence.
            frame_no=-1
            frame=None
            for start in range(0,len(indices),length):
                end=min(start+length,len(indices)); count=end-start
                images=np.zeros((length,1,size,size),np.float32)
                valid=np.arange(length)<count
                phase=np.full(length,-100,np.int64)
                tool_target=np.full((length,len(columns)),np.nan,np.float32)
                time=np.full(length,np.nan)
                seq=np.full(length,-1,np.int64)
                xy=np.full((length,2),np.nan,np.float32)
                av=np.zeros(length,bool)
                for j,index in enumerate(indices[start:end]):
                    while frame_no<int(index):
                        ok,frame=capture.read()
                        if not ok:
                            raise ValueError("Video ended before an annotated frame.")
                        frame_no+=1
                    grey=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                    images[j,0]=cv2.resize(grey,(size,size),interpolation=cv2.INTER_AREA)/255.
                phase[:count]=y[start:end]; tool_target[:count]=tool[start:end]
                time[:count]=times[start:end]; seq[:count]=np.arange(start,end)
                xy[:count]=aux[start:end]; av[:count]=aux_valid[start:end]
                path=cache/f"07_procedure_{i:04d}_clip_{start//length:04d}.npz"
                np.savez_compressed(path,images=images,valid=valid,phase=phase,tool=tool_target,
                                    time_s=time,sequence_index=seq,aux_xy=xy,aux_valid=av,
                                    landmarks=np.full((length,2),np.nan,np.float32))
                clips.append({"procedure_id":str(record["procedure_id"]),"split":record["split"],
                              "source_version":record["source_version"],"path":str(path),
                              "source_fps":fps,"first_original_frame":int(indices[start]),
                              "last_original_frame":int(indices[end-1]),"labelled_frames":count,
                              "auxiliary_frames":int(av.sum()),"tool_columns":columns})
        finally:
            capture.release()
    return clips,tool_columns

