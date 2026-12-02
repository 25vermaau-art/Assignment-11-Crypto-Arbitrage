def audit_trade(spread, gas_fee, min_profit=2.0):
    net = spread - gas_fee
    return float(net) if net >= min_profit else 0.0
