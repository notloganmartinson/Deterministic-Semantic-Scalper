SYSTEM INSTRUCTION: Continue integration based on CONTEXT.md.

TASK: Execute Phase C part 1 - Live State Arrays.
1. Modify `frictional_env.py` in the `hdrl-portfolio-executioner` directory. 
2. Add a background ZMQ SUB socket that connects to `tcp://localhost:5556` (the live quotes stream from Sprint 1).
3. Continually overwrite the environment's internal observation state array with the live `bid_price`, `bid_size`, `ask_price`, and `ask_size`. 
4. Ensure the SAC agent's `step()` function calculates its penalty logic (slippage) directly against this live spread rather than the previous Gaussian noise simulation.
