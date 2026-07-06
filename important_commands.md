# crafter

## activate the Crafter venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& ".\venv_crafter\Scripts\Activate.ps1"

## log into Weights & Biases
wandb login

## train a Crafter agent
python -m crafter_local.train

## run the trained Crafter agent and record experience
python -m crafter_local.record

## produce a textual summary from a saved Crafter experience
python -m crafter_local.summarize_experience --exp-dir "experience_dir\DEFAULT\exp_260627_201515_reward_DEFAULT"

## Add it to include image refrences
--use-image-refs

# minigrid

## activate the MiniGrid venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& ".\venv_minigrid\Scripts\Activate.ps1"

## log into Weights & Biases
wandb login

## train a MiniGrid agent
python -m minigrid_local.train

## run the trained MiniGrid agent on the saved environment
python -m minigrid_local.eval --best-model-path "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v\best_model" --num-episodes 500 --max-steps 70

## build experience from a trained MiniGrid run
python -m minigrid_local.build_experience --run-path "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v" --num-episodes 50 --max-steps 50 --mode optimal

## produce a textual summary from a saved MiniGrid experience (old prompt)
python -m shared.summarize --run-path "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v"

## produce a textual summary from a saved MiniGrid experience (NEW with image references and citations)
python -m shared.summarize --run-path "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v" --use-image-refs --prompt "with_images"

## validate and install MiniGrid requirements
Test-Path .\environments\requirements_minigrid.txt
python -m pip install -r .\environments\requirements_minigrid.txt

## define multiple prompt versions for the agent
shared\summarize.py

