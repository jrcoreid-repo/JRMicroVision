"""Bounded, allowlisted camera controls; only the capture process owns Picamera2."""
import json
import math
import time
from shared import encode_json

# key: (native, practical initial value, integer, unit)
SCALARS={
    "exposure_us":("ExposureTime",10000,True,"us"),
    "gain":("AnalogueGain",1.,False,"x"),
    "ev":("ExposureValue",0.,False,"EV"),
    "brightness":("Brightness",0.,False,""),
    "contrast":("Contrast",1.,False,""),
    "saturation":("Saturation",1.,False,""),
    "sharpness":("Sharpness",1.,False,""),
}
def number(v):return type(v) in (int,float) and math.isfinite(v)

def scalar_range(native,default,integer=False,cap=None):
    try:lo,hi,initial=native
    except (ValueError,TypeError):return None
    if not number(lo) or not number(hi):return None
    if cap is not None:hi=min(hi,cap)
    if integer:lo=math.ceil(lo);hi=math.floor(hi)
    if lo>hi:return None
    initial=initial if number(initial) and lo<=initial<=hi else min(hi,max(lo,default))
    if integer:initial=int(initial)
    return dict(kind="int" if integer else "float",min=lo,max=hi,default=initial)

def capabilities(native,fps,flicker_enums=None):
    result={}
    for key,(name,default,integer,unit) in SCALARS.items():
        if name not in native:continue
        if key in ("exposure_us","gain") and "AeEnable" not in native:continue
        limit=max(1,math.floor(1e6/fps)-1000) if key=="exposure_us" else None
        spec=scalar_range(native[name],default,integer,limit)
        if spec:
            if key in ("exposure_us","gain"):
                spec["min"]=max(1,spec["min"])
                if spec["min"]>spec["max"]:continue
                spec["default"]=max(spec["min"],spec["default"])
            result[key]=dict(**spec,unit=unit)
    if "AeEnable" in native and all(k in result for k in ("exposure_us","gain")):
        result["auto_exposure"]=dict(kind="bool",default=True)
    else:
        for k in ("exposure_us","gain"):result.pop(k,None)
    if "AwbEnable" in native and "ColourGains" in native:
        try:
            values=native["ColourGains"]
            for i,key in enumerate(("red_gain","blue_gain")):
                spec=scalar_range(tuple(v[i] if isinstance(v,(tuple,list)) else v for v in values),1.5)
                if spec:
                    # Zero gain would extinguish a channel, not a useful white balance.
                    spec["min"]=max(.1,spec["min"])
                    if spec["min"]<=spec["max"]:
                        spec["default"]=max(spec["min"],spec["default"]);result[key]=spec
            if "red_gain" in result and "blue_gain" in result:result["auto_white_balance"]=dict(kind="bool",default=True)
            else:
                result.pop("red_gain",None);result.pop("blue_gain",None)
        except (ValueError,TypeError,IndexError):pass
    if flicker_enums and "AeFlickerMode" in native and "AeFlickerPeriod" in native:
        spec=scalar_range(native["AeFlickerPeriod"],10000,True)
        if spec:
            options=[0]+[hz for hz,period in ((50,10000),(60,8333)) if spec["min"]<=period<=spec["max"]]
            if len(options)>1:result["flicker_hz"]=dict(kind="choice",values=options,default=0)
    return result

def defaults(caps):return {k:v["default"] for k,v in caps.items()}

def validate(caps,settings):
    """Complete configuration, strictly typed, no arbitrary libcamera keys."""
    if not isinstance(settings,dict) or set(settings)!=set(caps):
        raise ValueError("Settings do not match available camera controls; reload")
    out={}
    for key,spec in caps.items():
        v=settings[key];kind=spec["kind"]
        if kind=="bool":
            if type(v) is not bool:raise ValueError(f"Invalid {key}")
        elif kind=="choice":
            if type(v) is not int or v not in spec["values"]:raise ValueError(f"Invalid {key}")
        elif (not number(v) or (kind=="int" and type(v) is not int) or not spec["min"]<=v<=spec["max"]):
            raise ValueError(f"{key} out of supported range")
        out[key]=v
    return out

def native_controls(settings,flicker_enums=None):
    out={}
    for key,(name,_,__,___) in SCALARS.items():
        if key not in settings:continue
        if key in ("exposure_us","gain") and settings.get("auto_exposure",True):continue
        if key=="ev" and settings.get("auto_exposure") is False:continue
        out[name]=settings[key]
    if "auto_exposure" in settings:out["AeEnable"]=settings["auto_exposure"]
    if "auto_white_balance" in settings:
        out["AwbEnable"]=settings["auto_white_balance"]
        if not settings["auto_white_balance"]:out["ColourGains"]=(settings["red_gain"],settings["blue_gain"])
    if "flicker_hz" in settings and flicker_enums:
        hz=settings["flicker_hz"] if settings.get("auto_exposure") is not False else 0
        out["AeFlickerMode"]=flicker_enums[bool(hz)]
        if hz:out["AeFlickerPeriod"]=10000 if hz==50 else 8333
    return out

def get_flicker_enums():
    try:
        from libcamera import controls
        return {False:controls.AeFlickerModeEnum.FlickerOff,True:controls.AeFlickerModeEnum.FlickerManual}
    except (ImportError,AttributeError):return None

def mock_capabilities(fps):
    return capabilities({"ExposureTime":(100,100000,10000),"AnalogueGain":(1.,16.,1.),
        "AeEnable":(False,True,True),"ExposureValue":(-4.,4.,0.),"Brightness":(-1.,1.,0.),
        "Contrast":(0.,4.,1.),"Saturation":(0.,4.,1.),"Sharpness":(0.,4.,1.),
        "AwbEnable":(False,True,True),"ColourGains":((0.,0.),(8.,8.),(1.5,1.5)),
        "AeFlickerMode":(0,1,0),"AeFlickerPeriod":(100,100000,10000)},fps,{False:0,True:1})

def observed(metadata,frame_id,sensor_ns):
    out={"frame_id":frame_id,"sensor_ns":sensor_ns}
    for name in ("ExposureTime","AnalogueGain","DigitalGain","ColourTemperature","Lux","FrameDuration"):
        v=metadata.get(name)
        if number(v):out[name]=v
    gains=metadata.get("ColourGains")
    if isinstance(gains,(tuple,list)) and len(gains)==2 and all(number(v) for v in gains):out["ColourGains"]=list(gains)
    return out

class CameraRuntime:
    """Owns camera state; at most one pending command; ack means submitted to driver."""
    def __init__(self,commands,state,caps,apply,mock=False,flicker_enums=None):
        self.commands=commands;self.state=state;self.caps=caps;self.settings=defaults(caps)
        self.apply=apply;self.mock=mock;self.flicker_enums=flicker_enums
        self.ack=0;self.revision=0;self.error="";self.seq=0;self.last_write=0.;self.actual={}
        self.publish(force=True)
    def poll(self):
        item=self.commands.get(self.ack)
        if item is None:return
        ident,_,data=item
        try:
            settings=validate(self.caps,json.loads(data))
            self.apply(native_controls(settings,self.flicker_enums))
            self.settings=settings;self.revision+=1;self.error=""
        except Exception as exc:self.error=str(exc)[:200]
        self.ack=ident
        self.publish(force=True)
    def publish(self,metadata=None,frame_id=0,sensor_ns=0,force=False):
        now=time.monotonic()
        if not force and now-self.last_write<.5:return
        if metadata is not None:self.actual=observed(metadata,frame_id,sensor_ns)
        self.seq+=1;self.last_write=now
        self.state.put(self.seq,time.monotonic_ns(),encode_json(dict(capabilities=self.caps,settings=self.settings,
             actual=self.actual,ack_id=self.ack,revision=self.revision,error=self.error,mock=self.mock)))

def read_state(slot):
    item=slot.get(0) if slot is not None else None
    if item is None or time.monotonic_ns()-item[1]>3_000_000_000:return None
    return json.loads(item[2])
