@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /LD delay_bins.cpp /Fe:validation_cache\delay\delay_bins.dll /Fo:validation_cache\delay\delay_bins.obj
