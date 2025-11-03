#!/bin/bash

source ~/.bashrc
conda activate dynamic

# python run_asr.py -i DynamicSUPERB_TextGeneration_Filelist.txt -o ./TextGeneration_Transcriptions.jsonl
python run_asr.py -i DynamicSUPERB_Alternative_Filelist.txt -o ./Alternative_Transcriptions.jsonl