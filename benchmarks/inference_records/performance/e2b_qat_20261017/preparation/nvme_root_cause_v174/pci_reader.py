from pathlib import Path
import struct,json
rows=[]
for address in ['0000:8a:00.0','0000:8b:00.0','0000:20:03.2','0000:20:03.3']:
 try:
  b=(Path('/host-sys/bus/pci/devices')/address/'config').read_bytes();out=dict(BDF=address,read_bytes=len(b),config_hex=b.hex());pos=b[0x34];seen=set()
  while pos and pos not in seen and pos+2<len(b):
   seen.add(pos)
   if b[pos]==0x10 and pos+0x14<=len(b):
    cap,ctl,sta=struct.unpack_from('<IHH',b,pos+0xc);out['pcie']=dict(link_capability=hex(cap),link_control=hex(ctl),link_status=hex(sta),ASPM_enabled_bits=ctl&3,speed_encoding=sta&15,width=(sta>>4)&63,DLL_active_reporting_supported=bool(cap&0x100000),DLL_active_bit=bool(sta&0x2000))
   pos=b[pos+1]
  pos=0x100;seen=set();out['AER_registers']=[]
  while pos>=0x100 and pos not in seen and pos+4<=len(b):
   seen.add(pos);v=struct.unpack_from('<I',b,pos)[0]
   if v in (0,0xffffffff):break
   if v&0xffff==1 and pos+0x18<=len(b):
    vals=struct.unpack_from('<IIIII',b,pos+4);out['AER_registers'].append(dict(zip(['uncorrectable_status','uncorrectable_mask','uncorrectable_severity','correctable_status','correctable_mask'],[hex(x) for x in vals])))
   pos=v>>20
  rows.append(out)
 except OSError as e:rows.append(dict(BDF=address,error=str(e)))
print(json.dumps(rows,indent=2))
