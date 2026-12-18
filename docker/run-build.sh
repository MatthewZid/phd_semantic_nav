#!/bin/bash

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
cd $SCRIPT_DIR
docker build -t rosrviz .
cd $SCRIPT_DIR/..

debug="true"

if [ "$debug" = "true" ]; then
    docker build --target dev -t rosaudioclip -f docker/Dockerfile.phd .
else
    docker build --target production -t rosaudioclip -f docker/Dockerfile.phd .
fi