#!/bin/bash
cd ./sts_lightspeed || exit
cmake -G Ninja -S$PWD -B$PWD/build -DCMAKE_BUILD_TYPE=Release || exit
cd build || exit
ninja || exit
mv slaythespire* ../../stsrl
cd ../
cd ../
pip install --force-reinstall -e .