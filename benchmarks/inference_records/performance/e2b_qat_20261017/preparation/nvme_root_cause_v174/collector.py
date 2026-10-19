from pathlib import Path
import datetime,json,subprocess,hashlib
r=Path('/home/kd/Desktop/proj/gemma_swe');d=r/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/nvme_root_cause_v174';d.mkdir(exist_ok=False)
commands={
 'inventory':['lsblk','-e7','-o','NAME,PATH,MODEL,SERIAL,REV,SIZE,FSTYPE,MOUNTPOINTS'],
 'boot_history':['journalctl','--list-boots','--no-pager'],
 'controller_failure_history':['journalctl','_TRANSPORT=kernel','--since','2026-10-01','--grep','nvme[0-9]+: (controller is down|Disabling device|.*timeout)|PCIe Bus Error|AER:.*(error|Error)|Hardware Error|AMD-Vi:.*(fault|timeout)','--no-pager','-o','json','-n','500'],
 'recent_boot_pci_errors':['journalctl','_TRANSPORT=kernel','-b','0','--grep','AER|_OSC|DPC|nvme|AMD-Vi|Command line|NVRM: Xid','--until','2026-10-18 07:17:20 UTC','--utc','--no-pager','-n','500'],
 'failure3_window':['journalctl','_TRANSPORT=kernel','--since','2026-10-18 07:12:00 UTC','--until','2026-10-18 07:17:20 UTC','--utc','--no-pager'],
 'sensors':['sensors','-j'],
 'ipmitool_libraries':['ldd','/usr/bin/ipmitool'],
 'gpu_current':['nvidia-smi','-i','0,1,2,3,4,5','--query-gpu=index,pci.bus_id,power.draw,power.limit,temperature.gpu,utilization.gpu','--format=csv,noheader'],
}
receipts={}
for name,cmd in commands.items():
 try:
  p=subprocess.run(cmd,capture_output=True,timeout=15);(d/(name+'.stdout')).write_bytes(p.stdout);(d/(name+'.stderr')).write_bytes(p.stderr);receipts[name]=dict(command=cmd,exit_code=p.returncode,bytes=len(p.stdout))
 except subprocess.TimeoutExpired as e:
  (d/(name+'.stdout')).write_bytes(e.stdout or b'');(d/(name+'.stderr')).write_bytes(e.stderr or b'');receipts[name]=dict(command=cmd,timed_out=True)
fields={}
for ctrl in ['nvme0','nvme1']:
 root=Path('/sys/class/nvme')/ctrl;data={}
 for name in ['state','model','serial','firmware_rev','address','cntlid','numa_node','transport','subsysnqn','power/control','power/runtime_status']:
  try:data[name]=(root/name).read_text().strip()
  except OSError as e:data[name]=dict(errno=e.errno)
 fields[ctrl]=data
for address in ['0000:8a:00.0','0000:8b:00.0','0000:20:03.2','0000:20:03.3']:
 root=Path('/sys/bus/pci/devices')/address;data={}
 for name in ['current_link_speed','current_link_width','max_link_speed','max_link_width','power/control','power/runtime_status','power/runtime_active_time','power/runtime_suspended_time','power_state','numa_node','aer_dev_correctable','aer_dev_nonfatal','aer_dev_fatal','aer_rootport_total_err_cor','aer_rootport_total_err_nonfatal','aer_rootport_total_err_fatal']:
  try:data[name]=(root/name).read_text().strip()
  except OSError as e:data[name]=dict(errno=e.errno)
 fields[address]=data
for name in ['board_vendor','board_name','board_version','bios_vendor','bios_version','bios_date']:
 fields[name]=(Path('/sys/class/dmi/id')/name).read_text().strip()
fields['boot_id']=Path('/proc/sys/kernel/random/boot_id').read_text().strip();fields['cmdline']=Path('/proc/cmdline').read_text().strip()
(d/'sysfs.json').write_text(json.dumps(fields,indent=2)+'\n')
image='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
for dev in ['nvme0','nvme1']:
 cmd=['docker','run','--rm','--network','none','--read-only','--cpus','1','--cpuset-cpus','30','--memory','128m','--memory-swap','128m','--pids-limit','32','--cap-drop','ALL','--cap-add','SYS_ADMIN','--security-opt','no-new-privileges','--device',f'/dev/{dev}:/dev/{dev}:r','--mount','type=bind,src=/usr/sbin/smartctl,dst=/usr/sbin/smartctl,readonly','--entrypoint','/usr/sbin/smartctl',image,'-x','-j',f'/dev/{dev}']
 try:
  p=subprocess.run(cmd,capture_output=True,timeout=20);(d/(dev+'_smart.json')).write_bytes(p.stdout);(d/(dev+'_smart.stderr')).write_bytes(p.stderr);receipts[dev+'_smart']=dict(command=cmd,exit_code=p.returncode)
 except subprocess.TimeoutExpired as e:receipts[dev+'_smart']=dict(command=cmd,timeout=True)
(d/'collection.json').write_text(json.dumps(dict(timestamp_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),commands=receipts,user_hardware_statement='No hardware changes; three 2000W PSUs for the whole system.',scope='Read-only diagnostic commands, no tests/load/reset/firmware/feature changes. Device health ioctl uses required admin capability with read-only device access. Root-disk failure evidence only.'),indent=2)+'\n')
(d/'collector.py').write_text(Path(__file__).read_text())
print(json.dumps(dict(directory=str(d),commands={k:v.get('exit_code','timeout') for k,v in receipts.items()},controller_state={x:fields[x]['state'] for x in ['nvme0','nvme1']},pci_AER={x:{k:v for k,v in fields[x].items() if k.startswith('aer_')} for x in fields if x.startswith('0000')}),indent=2))
