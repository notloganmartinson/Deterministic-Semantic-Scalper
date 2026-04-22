# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False
import numpy as np
cimport numpy as cnp
from libc.stdlib cimport rand, RAND_MAX

cdef class LatencyQueue:
    cdef:
        double[:] order_timestamps
        int[:] order_actions
        double[:] order_prices
        int head
        int tail
        int capacity

    def __init__(self, capacity=1000):
        self.capacity = capacity
        self.order_timestamps = np.zeros(capacity, dtype=np.float64)
        self.order_actions = np.zeros(capacity, dtype=np.int32)
        self.order_prices = np.zeros(capacity, dtype=np.float64)
        self.head = 0
        self.tail = 0

    cdef int push(self, double timestamp, int action, double price):
        cdef int next_tail = (self.tail + 1) % self.capacity
        if next_tail == self.head:
            return 0 # Overflow
        self.order_timestamps[self.tail] = timestamp
        self.order_actions[self.tail] = action
        self.order_prices[self.tail] = price
        self.tail = next_tail
        return 1

    cdef int pop(self, double* out_timestamp, int* out_action, double* out_price):
        if self.head == self.tail:
            return 0 # empty
        out_timestamp[0] = self.order_timestamps[self.head]
        out_action[0] = self.order_actions[self.head]
        out_price[0] = self.order_prices[self.head]
        self.head = (self.head + 1) % self.capacity
        return 1

    cdef int peek(self, double* out_timestamp, int* out_action, double* out_price):
        if self.head == self.tail:
            return 0
        out_timestamp[0] = self.order_timestamps[self.head]
        out_action[0] = self.order_actions[self.head]
        out_price[0] = self.order_prices[self.head]
        return 1

    cdef void clear(self):
        self.head = 0
        self.tail = 0

cdef class MatchingEngine:
    cdef LatencyQueue queue
    cdef double latency_ms
    
    def __init__(self, double latency_ms=10.0):
        self.queue = LatencyQueue(1000)
        self.latency_ms = latency_ms

    def reset(self):
        self.queue.clear()

    def process_step(self, double current_timestamp_ms, int action, double bid_price, double ask_price, double current_position):
        cdef double reward = 0.0
        cdef double live_spread = ask_price - bid_price
        if live_spread < 0.01:
            live_spread = 0.01
            
        cdef double new_position = current_position
        cdef double jitter
        cdef double execution_time
        cdef int push_success = 1
        cdef double order_price = 0.0
        
        # Determine the intended order price based on the current L2 snapshot
        if action == 1: # Limit Buy (Pegs to top of book bid)
            order_price = bid_price
        elif action == 2: # Limit Sell (Pegs to top of book ask)
            order_price = ask_price
        elif action == 3: # Market Buy (Crosses the spread to the ask)
            order_price = ask_price
        elif action == 4: # Market Sell (Crosses the spread to the bid)
            order_price = bid_price

        # Add new action to latency queue if not hold
        if action != 0:
            # We add probabilistic jitter to the latency (e.g. +/- 2ms)
            jitter = ((rand() / <double>RAND_MAX) * 4.0) - 2.0
            execution_time = current_timestamp_ms + self.latency_ms + jitter
            push_success = self.queue.push(execution_time, action, order_price)
            if push_success == 0:
                reward -= 0.5 # Heavy penalty for queue overflow (spamming orders)

        cdef double queued_ts = 0.0
        cdef int queued_action = 0
        cdef double queued_price = 0.0
        
        cdef double current_mid = (bid_price + ask_price) / 2.0
        cdef double rebate = 0.002 # Maker rebate
        cdef double taker_fee = 0.002 # Taker fee
        cdef double instant_pnl = 0.0
        
        # Process all orders that have matured past their latency delay
        while self.queue.peek(&queued_ts, &queued_action, &queued_price):
            if current_timestamp_ms >= queued_ts:
                self.queue.pop(&queued_ts, &queued_action, &queued_price)
                
                if queued_action == 1: # Limit Buy IOC (Delayed by latency)
                    # Conservative fill logic:
                    # We are at the BACK of the queue. We only fill if the price drops through us 
                    # (adverse selection) or the ask hits our bid.
                    if ask_price <= queued_price or bid_price < queued_price:
                        new_position += 1.0
                        # Instant mark-to-market PnL
                        instant_pnl = current_mid - queued_price
                        reward += (instant_pnl + rebate)
                    else:
                        # Missed the fill because we were at the back of the line and price moved away
                        reward += 0.0
                        
                elif queued_action == 2: # Limit Sell IOC (Delayed by latency)
                    if bid_price >= queued_price or ask_price > queued_price:
                        new_position -= 1.0
                        instant_pnl = queued_price - current_mid
                        reward += (instant_pnl + rebate)
                    else:
                        # Missed the fill
                        reward += 0.0
                        
                elif queued_action == 3: # Market Buy
                    new_position += 1.0
                    instant_pnl = current_mid - queued_price
                    reward += (instant_pnl - taker_fee)
                    
                elif queued_action == 4: # Market Sell
                    new_position -= 1.0
                    instant_pnl = queued_price - current_mid
                    reward += (instant_pnl - taker_fee)
            else:
                break
                
        return new_position, reward
