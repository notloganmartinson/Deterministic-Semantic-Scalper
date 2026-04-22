from multiprocessing import shared_memory
import numpy as np
import time

class SharedMemoryBus:
    """
    Ultra-Low Latency IPC via Shared Memory.
    V2 Matrix Layout: Supports multi-ticker simultaneous tracking.
    """
    def __init__(self, name="lob_state_bus", max_tickers=50, state_dim=2055, create=True):
        self.name = name
        self.max_tickers = max_tickers
        self.state_dim = state_dim
        
        # 8 bytes per float64
        self.size = max_tickers * state_dim * 8 
        self.create = create
        self.shape = (self.max_tickers, self.state_dim)
        
        try:
            if create:
                try:
                    self.shm = shared_memory.SharedMemory(create=True, name=self.name, size=self.size)
                except FileExistsError:
                    self.shm = shared_memory.SharedMemory(name=self.name)
            else:
                self.shm = shared_memory.SharedMemory(name=self.name)
                
            # Define memory layout as a 2D Matrix
            self.matrix = np.ndarray(self.shape, dtype=np.float64, buffer=self.shm.buf)
            print(f"[{'CREATOR' if create else 'LISTENER'}] Attached to Shared Memory Matrix: {self.name} | Shape: {self.shape}")
        except Exception as e:
            print(f"Failed to initialize Shared Memory: {e}")

    def write_ticker_state(self, ticker_index: int, state_array):
        """
        O(1) memory copy directly into the specific row representing the ticker.
        """
        if ticker_index >= self.max_tickers:
            raise ValueError(f"Ticker index {ticker_index} exceeds max_tickers {self.max_tickers}")
        
        length = len(state_array)
        self.matrix[ticker_index, :length] = state_array
        
    def read_ticker_state(self, ticker_index: int, length: int):
        """
        Reads just the specific ticker's state vector.
        """
        return self.matrix[ticker_index, :length].copy()

    def read_all_states(self):
        """
        O(1) fetch of the entire market universe across all monitored tickers.
        """
        return self.matrix.copy()

    def close(self):
        try:
            self.shm.close()
            if self.create:
                self.shm.unlink()
            print(f"Closed Shared Memory Block: {self.name}")
        except:
            pass

if __name__ == "__main__":
    print("Testing Shared Memory IPC Matrix (Asset Scale)...")
    
    # 1. Setup Producer
    bus_writer = SharedMemoryBus(name="multi_asset_ipc", create=True)
    
    # Ticker 0 (e.g., AAPL) Update
    aapl_state = np.array([150.00, 150.05, 0.85, 1.2, 3.4, 5.6], dtype=np.float64)
    bus_writer.write_ticker_state(ticker_index=0, state_array=aapl_state)
    
    # Ticker 1 (e.g., MSFT) Update
    msft_state = np.array([250.00, 250.01, -0.20, 1.0, 9.9, 0.0], dtype=np.float64)
    bus_writer.write_ticker_state(ticker_index=1, state_array=msft_state)
    
    print("Writer: Flushed Market States to IPC Matrix.")
    
    # 2. Setup Consumer
    bus_reader = SharedMemoryBus(name="multi_asset_ipc", create=False)
    
    aapl_read = bus_reader.read_ticker_state(0, len(aapl_state))
    msft_read = bus_reader.read_ticker_state(1, len(msft_state))
    
    print(f"\nReader: Fetched AAPL State: {aapl_read}")
    print(f"Reader: Fetched MSFT State: {msft_read}")
    
    # Read entire market structure at once
    entire_market = bus_reader.read_all_states()
    print(f"\nReader: Entire Market Tensor Shape: {entire_market.shape}")
    
    # Cleanup
    bus_reader.close()
    bus_writer.close()
