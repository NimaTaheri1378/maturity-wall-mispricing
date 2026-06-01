select borrower_name, borrower_id, ticker, sic_code, borrower_type, lpc_deal_id,
               deal_amount, deal_amount_converted, deal_active_date, deal_currency,
               deal_purpose, deal_refinancing, lpc_tranche_id, tranche_type,
               tranche_active_date, tranche_maturity_date, tranche_amount,
               tranche_amount_converted, tranche_currency, tranche_cusip, seniority_type,
               secured, repayment_type, primary_purpose, secondary_purpose,
               tranche_refinancing, base_reference_rate, margin_bps, base_rate_margin_bps,
               all_in_spread_drawn_bps, all_in_spread_undrawn_bps, commitment_fee_bps,
               covenants, max_leverage_ratio, max_debt_to_cash_flow,
               max_sr_debt_to_cash_flow, min_fixed_charge_coverage_ratio,
               min_debt_service_coverage_ratio, min_interest_coverage_ratio,
               min_cash_interest_coverage_ratio, all_covenants_financial
        from tr_dealscan.dealscan
        where tranche_active_date >= '{year}-01-01'
          and tranche_active_date < '{next_year}-01-01'
