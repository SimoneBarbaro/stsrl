@echo off
cd sts_lightspeed
cmake -G Ninja -S%cd% -B%cd%\build -DCMAKE_BUILD_TYPE=Release
cd build
ninja
move /y slaythespire* ..\..\stsrl
cd ..
cd ..
pip install --force-reinstall .