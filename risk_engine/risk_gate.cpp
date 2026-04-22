#include <iostream>
#include <string>
#include <unordered_map>
#include <cmath>

struct Order {
    std::string ticker;
    int side; // 1 for Buy, -1 for Sell
    double qty;
    double price;
};

class InstitutionalRiskEngine {
private:
    double max_order_notional = 100000.0;     // $100k maximum value for a single order (Fat-finger check)
    double max_position_notional = 500000.0;  // $500k maximum gross position limit
    std::unordered_map<std::string, double> current_positions;
    
public:
    bool evaluate_order(const Order& order) {
        double order_notional = order.qty * order.price;
        
        // 1. Fat Finger Check
        if (order_notional > max_order_notional) {
            std::cerr << "\n🚨 [RISK REJECT] Fat-Finger Detected! Order value ($" 
                      << order_notional << ") exceeds hard limit ($" 
                      << max_order_notional << ")." << std::endl;
            return false;
        }
        
        // 2. Position Limit Check
        double current_pos = current_positions[order.ticker];
        double new_pos = current_pos + (order.side * order.qty);
        double new_pos_notional = std::abs(new_pos) * order.price;
        
        if (new_pos_notional > max_position_notional) {
            std::cerr << "\n🚨 [RISK REJECT] Max Position Exceeded! Projected position notional ($" 
                      << new_pos_notional << ") > Limit ($" 
                      << max_position_notional << ")." << std::endl;
            return false;
        }
        
        // 3. Margin Verification (Simplified)
        // A true system would dynamically ping the clearing firm here via FIX.
        
        current_positions[order.ticker] = new_pos;
        std::cout << "✅ [RISK CLEAR] Order approved. " << order.ticker << " Position: " << new_pos << " shares." << std::endl;
        return true;
    }
};

int main() {
    std::cout << "=== HDRL C++ Deterministic Risk Engine Initialized ===" << std::endl;
    InstitutionalRiskEngine risk_engine;
    
    // Test 1: Standard compliant order
    Order o1 = {"XYZ", 1, 100, 150.0}; // $15,000 value
    std::cout << "\nTesting Order 1 (100 shares @ $150):";
    risk_engine.evaluate_order(o1);
    
    // Test 2: AI Hallucination / Fat-Finger Order
    Order o2 = {"XYZ", 1, 10000, 150.0}; // $1,500,000 value
    std::cout << "\nTesting Order 2 (10,000 shares @ $150 - AI hallucinated quantity):";
    risk_engine.evaluate_order(o2);
    
    return 0;
}
