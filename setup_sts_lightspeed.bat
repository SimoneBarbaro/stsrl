@echo off
cd sts_lightspeed
cmake -G Ninja -S%cd% -B%cd%\build
cd build
ninja
move /y slaythespire* ..\..\stsrl
cd ..
cd ..
pip install --force-reinstall .