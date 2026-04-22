# System 3: HDRL Execution Agent
# Isolated hardware boundaries from the LLM
FROM pytorch/pytorch:2.2.1-cuda12.1-cudnn8-runtime

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Need Cython compiled dependencies
RUN pip install setuptools Cython
COPY setup_cython.py .

# Copy the execution agent and environments
COPY hdrl-executioner/ /app/hdrl-executioner/
COPY ipc/ /app/ipc/

# Rebuild the C extensions in the container
RUN python setup_cython.py build_ext --inplace

# The container would run the live execution loop hooking into IPC and the Risk Gate
# CMD ["python", "hdrl-executioner/live_execution.py"]
CMD ["echo", "System 3 (RL Executioner) Container Ready"]
