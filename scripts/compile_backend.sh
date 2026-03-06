#!/bin/sh

cd mstealer/backend/booster/lib/source/ && make clean && make
cd .. && make
cd .. && make
