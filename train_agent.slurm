#!/bin/bash
#SBATCH -A oamir_prj
#SBATCH -p h200-dds        <--- CHANGE THIS LINE
#SBATCH --qos=contrib      <--- CHANGE THIS LINE
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --job-name=new_gpu_job
#SBATCH --output=job_output_%j.out
#SBATCH --error=job_error_%j.err

# Navigate to your new project folder
cd ~/Your-New-Project-Folder

# Activate the environment
source venv/bin/activate

# Run the script
python src/your_new_script.py