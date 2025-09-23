import subprocess
from tqdm import tqdm

"""
Runs all JTT experiments from commands.txt for grid search
"""

def run_shell_commands_from_file(file_path):
    with open(file_path, 'r') as file:
        for line in tqdm(file):
            line = line.strip()  # Remove any leading/trailing whitespace or newline characters
            if line and not line.startswith('#'):  # Skip empty lines
                # print(f"\n\nRunning {line}...\n")
                try:
                    # Run the command as a subprocess
                    subprocess.run(line, shell=True, check=True)
                except subprocess.CalledProcessError as e:
                    print(f"Error executing command: {line}")
                    print(f"Error: {e}")

file_path = 'commands.txt'  
run_shell_commands_from_file(file_path)
  