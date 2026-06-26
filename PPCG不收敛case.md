在 4GaAs 体系第 4 轮 SCF 的 k-point 9，出现了第一次不收敛的问题，可以看到 `err[end]` 即使在后面阶段，也会突然跳到较大的数，导致迭代次数到达上限后获得的解并不精确，这进一步会引发下一轮 SCF 收敛更加困难。
```
[PPCG] solving k-point 9
[PPCG INIT] n_extra=4 n_work=50 n_band_l=46 h_err[ex0]=0.00568314 h_err[exN]=0.0423452
[PPCG INIT] n_extra=4 n_work=50 trG=-2.36176 n_act=46 trtol=1.94455e-05
[PPCG] iter=0 err[0]=0.00220874 err[end]=0.00939304 err[extra]=0.0423452 ethr=2.86708e-06 locked=0/46 trdif=-1 trtol=1.94455e-05
[PPCG] iter=19 err[0]=3.39257e-05 err[end]=0.0315241 err[extra]=5.35001 ethr=2.86708e-06 locked=0/46 trdif=6.62261 trtol=1.94455e-05
[PPCG] iter=20 err[0]=3.4291e-05 err[end]=6.38639 err[extra]=9.87175 ethr=2.86708e-06 locked=26/46 trdif=-1 trtol=1.2822e-05 [post-RR]
[PPCG] iter=39 err[0]=3.4291e-05 err[end]=0.00108944 err[extra]=0.183249 ethr=2.86708e-06 locked=26/46 trdif=3.1468 trtol=1.2822e-05
[PPCG] iter=40 err[0]=3.39206e-05 err[end]=0.073295 err[extra]=10.9475 ethr=2.86708e-06 locked=28/46 trdif=-1 trtol=1.2164e-05 [post-RR]
[PPCG] iter=59 err[0]=3.39206e-05 err[end]=0.110993 err[extra]=0.355574 ethr=2.86708e-06 locked=28/46 trdif=0.233812 trtol=1.2164e-05
[PPCG] iter=60 err[0]=3.37614e-05 err[end]=3.44066 err[extra]=11.8069 ethr=2.86708e-06 locked=31/46 trdif=-1 trtol=1.11041e-05 [post-RR]
[PPCG] iter=79 err[0]=3.37614e-05 err[end]=0.0627525 err[extra]=0.126983 ethr=2.86708e-06 locked=31/46 trdif=1.64374 trtol=1.11041e-05
[PPCG] iter=80 err[0]=3.45163e-05 err[end]=0.0477093 err[extra]=5.46471 ethr=2.86708e-06 locked=32/46 trdif=-1 trtol=1.07276e-05 [post-RR]
[PPCG] iter=99 err[0]=3.45163e-05 err[end]=0.0116243 err[extra]=0.0119353 ethr=2.86708e-06 locked=32/46 trdif=0.000483184 trtol=1.07276e-05
[PPCG] done: niter=100 final_err[0]=3.44187e-05 final_err[end]=0.00937163 final_err[extra]=0.0119353 eigen[0]=-0.601224

```