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

## where the MiniGrid eval output goes
This command prints episode rewards and aggregate metrics to the terminal only.
It does not create a new `experiences` folder. If you pass `--record-agent`, videos are saved under `trained_agent_minigrid\run-...\eval_videos`.

## build experience from a trained MiniGrid run
python -m minigrid_local.build_experience --run-path "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v" --num-episodes 50 --max-steps 50 --mode optimal

## where the MiniGrid experience logs go
Build experience writes the CSV and PNG frames under `trained_agent_minigrid\run-...\experiences\experience-<timestamp>-ep_<num>-mode_<mode>\`.

## produce a textual summary from a saved MiniGrid experience
python -m shared.summarize --run-path "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v"

## produce a MiniGrid summary with image chunk references in the response
python -m shared.summarize --run-path "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v" --use-image-refs

## produce a textual summary from a specific MiniGrid CSV
python -m shared.summarize --experience-csv-path "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v\experiences\experience-20260719_115939-ep_50-mode_optimal\experience_steps.csv"

## produce a MiniGrid CSV summary with image chunk references in the response
python -m shared.summarize --experience-csv-path "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v\experiences\experience-20260719_115939-ep_50-mode_optimal\experience_steps.csv" --use-image-refs

## validate and install MiniGrid requirements
Test-Path .\environments\requirements_minigrid.txt
python -m pip install -r .\environments\requirements_minigrid.txt

## define multiple prompt versions for the agent
shared\summarize.py

# activating frame_description_viewer.py

## open the Crafter description-frame viewer
python tmp/src/frame_description_viewer.py --environment crafter --json-path "tmp/notes/updated_frames.json"

## open the MiniGrid description-frame viewer
python tmp/src/frame_description_viewer.py --environment minigrid --json-path "tmp/notes/minigrid/description_frames.json" --images-dir "trained_agent_minigrid\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v\experiences\experience-20260719_115939-ep_50-mode_optimal"