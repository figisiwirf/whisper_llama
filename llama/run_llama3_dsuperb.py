import argparse
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
from datasets import load_dataset, Dataset
from tqdm import tqdm
from pathlib import Path
import json
import glob
import os
from transformers import AutoTokenizer, AutoModelForCausalLM


HF_TOKEN = os.getenv("HF_TOKEN") # export HF_TOKEN='your_token'

SYSTEM_PROMPT = """
You are a helpful and concise AI. 
Focus on the given transcription(s) and respond directly to the instruction without providing unnecessary details or explanations. 
Do not repeat or elaborate unless explicitly requested.
""".strip()

def parse_arguments():
    parser = argparse.ArgumentParser(description="Run ASR")
    
    # Add arguments
    parser.add_argument("--input_jsonl", "-i", help="A jsonl file.", type=str, required=True)
    parser.add_argument("--p_dataset", type=Path, default='/livingrooms/wcchen/Dynamic_Datasets/')
    parser.add_argument("--p_save", type=Path, required=True)
    parser.add_argument("--model_id", default="meta-llama/Llama-3.1-8B-Instruct", type=str)
    # parser.add_argument("--batch_size", default=16, type=int)

    parser.add_argument("--max_new_tokens", default=256, type=int)
    return parser.parse_args()

def read_wavs(p_wav):
    """
    Read all the wave files in the same directory as `p_wav`, including itself.
    
    The function assumes that the wave files are named as follows:
    
    - The first wave file is named as `p_wav`.
    - The second wave file is named as `p_wav.stem + "_pair2." + p_wav.suffix`.
    - The third wave file is named as `p_wav.stem + "_pair3." + p_wav.suffix`.
    - And so on.
    
    The function will return a list of strings, where each string is the path to a wave file.
    """
    wavs = [str(p_wav)]
    index = 2
    while True:
        pair_wav_key = '{}_pair{}.{}'.format(p_wav.stem, index, 'wav')
        pair_wav_path = p_wav.parent / pair_wav_key
        if pair_wav_path.exists():
            wavs.append(str(pair_wav_path))
            index += 1
        else:
            break
    return wavs

def split_into_batches(input_list, batch_size):
    return [input_list[i:i + batch_size] for i in range(0, len(input_list), batch_size)]

def main(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16, device_map="auto",
        token=HF_TOKEN,
    )

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    datas = [json.loads(line) for line in open(args.input_jsonl).readlines()]
    wav2text = {
        example['path']: example['text'] for example in datas
    }
    print("The mapping wav2text loaded!")

    model_name = 'whisper-llama/whisper-v3-large-llama-31-8b-it'
    metafiles = list(args.p_dataset.glob('*/metadata.json'))
    import random
    random.shuffle(metafiles)
    # metafiles.reverse()
    for metafile in metafiles:
    # for metafile in tqdm(args.p_dataset.glob('*/metadata.json')):
        taskname = metafile.parent.name
        print('Processing {}'.format(taskname))
        metadata = json.load(metafile.open('r'))
        savefile = args.p_save / model_name / '{}.json'.format(taskname)
        savefile.parent.mkdir(parents=True, exist_ok=True)

        if savefile.exists():
            print('Skip {}...'.format(taskname))
            continue

        if taskname not in [
            # 'Emergency_traffic_detection_ETD',
            # 'PhonologicalFeatureClassification_VoxAngeles-Phone'
            # 'Dialogue_Act_Classification_SLUE-HVB'
            # 'MARBLEGenreClassification_MTGGenre-Fold1'
            'SuperbSV_SuperbHiddenSet',
            'SpeakerVerification_LibriSpeech-TestOther'
        ]:
            print('Skip {}'.format(taskname))
            continue

        for pwav, example in tqdm(metadata.items()):
            p_wav = args.p_dataset / metafile.parent / pwav

            # Read all the wave files
            wavs = read_wavs(p_wav)

            text_input = ""
            # Create the query
            if p_wav.exists():        
                for i, wav in enumerate(wavs):
                    if i == 0:
                        text_input += "{}\n".format(wav2text[wav])
                        # text_input += "The transcription in utterance is {}\n".format(wav2text[wav])
                    else:
                        text_input += "{}\n".format(i+1, wav2text[wav])
                        # text_input += "The transcription in utterance{} is {}\n".format(i+1, wav2text[wav])
            if 'text' in example:
                    example['instruction'] = 'The text is: {}\n{}'.format(example['text'], example['instruction'])
            
            
            text_input += "Respond briefly based on the transcription(s) above.\n{}".format(example["instruction"])

            input_query = [
                {"role": "system", "content": SYSTEM_PROMPT}, 
                {"role": "user", "content": text_input}
            ]

            input_ids = tokenizer.apply_chat_template(
                input_query, add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)
                
            outputs = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
                attention_mask=None,
            )

            response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)

            # Record response
            metadata[pwav]['sllm_name'] = model_name
            metadata[pwav]['sllm_response'] = response

        # Save the results
        json.dump(metadata, savefile.open('w'), indent=4, ensure_ascii=False)
        print('Done {}'.format(metafile.parent.name))





if __name__ == "__main__":
    args = parse_arguments()
    main(args)