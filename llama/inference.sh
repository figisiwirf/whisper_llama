#!/bin/bash

source ~/.bashrc
conda activate dynamic

export HF_TOKEN="<YOUR_TOKEN>"
# python run_llama3_dsuperb.py \
#     --input_jsonl ../whisper/TextGeneration_Transcriptions.jsonl \
#     --p_dataset /livingrooms/wcchen/DynamicSUPERB_Tasks/DynamicSUPERB_TextGeneration_Tasks/ \
#     --p_save /home/wcchen/dynamic-superb/api/inference/Results/
