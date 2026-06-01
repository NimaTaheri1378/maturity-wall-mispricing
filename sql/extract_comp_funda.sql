select gvkey, datadate, fyear, fyr, indfmt, consol, popsrc, datafmt, tic,
               cusip, conm, curcd, sich as sic, naicsh as naics, at, act, lct, lt, dltt, dlc, che,
               sale, revt, cogs, oibdp, ebitda, xint, ib, ni, ceq, seq, pstk,
               txdb, capx, ppent, prcc_f, csho
        from comp.funda
        where datadate >= '{year}-01-01'
          and datadate < '{next_year}-01-01'
          and indfmt = 'INDL'
          and datafmt = 'STD'
          and popsrc = 'D'
          and consol = 'C'
