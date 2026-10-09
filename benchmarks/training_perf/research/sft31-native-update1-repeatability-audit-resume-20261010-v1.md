Two comparable native update1 runs show1.43464% global reduced gradient-norm variation.

The attention-controlV2 norm is4.7736440181575075; the q59fixtureV2 norm is4.70515939733893 (delta−0.0684846208186). All six ranks agree within each job and every reduced-gradient digest differs acrossjobs. All six forward loss contributions are exactly equal. Commoninitial220/names, batch0/global417, input/target geometry, warmupreset/Adam1, baseexecutedSFTsource and242 common source pins match.

Observer bindings differ: first-local-B plus rank1 attentioncapture versus rank3 q58/q59 boundarycapture. This is two native observations, not a controlled repeat distribution. Native attention/collective scheduling and observer effects remain unseparated. The historical raw delta is about−2.95449%; baselinevariation cannot be subtracted from that number or establish raw correctness. Raw quality rejection remains unchanged.

A held CPU proposal reads only named q58/q59 LoRA-B endparameters and firstmoments across12 retained shardfiles:6,291,456B selectedpayload, plus boundedheaders, FP32 metrics only,512MiBRAM/20s/64MiB hardread ceiling. No arrays have been read and no newGPUrun is needed. Firstmoments reflect clipped Adam/BF16 state, not first unreduced local gradients. Root admission is required.
