# Cluster step: qiskit-c-api-demo on a Linux node

Start after Section 5 of the notebook: `data/` holds the three input files. Steps 2–5 run in bash on the node.

Network: building downloads git submodules, Rust toolchains and crates, and nlohmann/json; the run calls IBM Quantum from rank 0.
Build where there is internet (a cloud VM, or a cluster's login node). The node that runs rank 0 must reach `quantum.cloud.ibm.com`, directly or through the site's proxy.

## 1. Copy the inputs (on your laptop, in this folder)

```sh
scp data/fcidump_methane.txt data/parameters_methane.json data/initial_occupancies_methane.json \
    c-api-demo-methane.patch <user>@<node>:~/hipc/
```

## 2. Prepare the node

Ubuntu 24.04:

```sh
sudo apt-get update && sudo apt-get install -y build-essential cmake git pkg-config libssl-dev zlib1g-dev \
  python3-dev openmpi-bin libopenmpi-dev libopenblas-dev libeigen3-dev
```

Cluster, no root: `module load gcc cmake openmpi openblas eigen python` (site names vary; Eigen 3.4, not 5; Python ≥ 3.11).

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && . ~/.cargo/env
```

## 3. Build

```sh
git clone --recursive https://github.com/qiskit-community/qiskit-c-api-demo ~/qiskit-c-api-demo
cd ~/qiskit-c-api-demo
cp ~/hipc/*.txt ~/hipc/*.json data/
git apply ~/hipc/c-api-demo-methane.patch
(cd deps/qiskit && make c)
(cd deps/qrmi && cargo build --release)
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
```

The patch changes four lines. In `src/main.cpp` it changes the two input paths (the demo README's step for another molecule). In `src/sbd_helper.hpp` it parses `--energy_target` and `--energy_variance` into the variables they name; upstream stores them in `init`, so every molecule except Fe4S4 reports `Energy = 0`.

## 4. Real QPU, one node

```sh
export QISKIT_IBM_TOKEN="<API key>"
export QISKIT_IBM_INSTANCE="<CRN>"
export OMP_NUM_THREADS=4
mpirun -np 4 ./c-api-demo --fcidump ../data/fcidump_methane.txt \
  --recovery 3 --number_of_samples 500 --num_shots 300000 --tolerance 1.0e-3 --max_time 600 \
  --energy_target -80.6 --energy_variance 1.0 --adet_comm_size 2 --bdet_comm_size 2 \
  --backend_name ibm_fez | grep -E "Elapsed|Energy ="
```

Rank 0 builds the circuit from `parameters_methane.json`, transpiles it for `ibm_fez`, and samples it through QRMI. Then all 4 ranks diagonalize.
The number of ranks must be a multiple of adet × bdet. Leave `-v` off under MPI, because every rank prints it.
If `~/.qiskit/qiskit-ibm.json` exists, the binary takes the token from it and ignores the two variables.
A rejected token ends in a segmentation fault right after `QRMI Error : failed to start a task.`

## 5. HPC job (Slurm)

```sh
cat > ~/sqd.sbatch <<'EOF'
#!/bin/bash
#SBATCH --job-name=sqd
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd ~/qiskit-c-api-demo/build
srun ./c-api-demo --fcidump ../data/fcidump_methane.txt \
  --recovery 3 --number_of_samples 4000 --num_shots 300000 --tolerance 1.0e-3 --max_time 3000 \
  --energy_target -80.6 --energy_variance 1.0 --adet_comm_size 4 --bdet_comm_size 2 \
  --backend_name ibm_fez
EOF
sbatch ~/sqd.sbatch          # submit from the shell where the two QISKIT_IBM_* variables are exported
```

Compared with step 4, only the launcher and the size changed. `--number_of_samples 4000` allows up to 8,000 strings, so d ≤ 6.4 × 10⁷, split 4 × 2 over 8 ranks.
The binary initializes MPI with `MPI_THREAD_FUNNELED`, so a few ranks per node, each with OpenMP threads across its cores, is safe.
On sites with the QRMI Slurm plugin ([spank-plugins](https://github.com/qiskit-community/spank-plugins)), the QPU becomes a job resource: add `#SBATCH --gres=qpu:1` and `#SBATCH --qpu=ibm_fez`. The plugin marks this syntax as subject to change.

## Notes

- Runs of the same problem on different rank counts should print the same `Energy` to about 14 digits; only the last digit or two may differ.
- The demo pins SBD v1.1.0~3, which passes the integrals between ranks at 6 significant digits. For this molecule that lowers every energy by 6.5 × 10⁻⁵ Ha. SBD fixed this upstream in commit 63c1c79.
- `-DCMAKE_BUILD_TYPE=Release` is not in the demo's README; without it the solver ran 4.5× slower.
