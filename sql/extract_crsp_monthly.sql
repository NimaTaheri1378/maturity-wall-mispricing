select permno, permco, yyyymm, mthcaldt as date, mthret as ret,
               mthretx as retx, mthprc as prc, mthcap as mktcap, mthvol as vol,
               mthprevprc as prev_prc, mthprevcap as prev_mktcap, cusip, ticker,
               issuernm, usincflg, issuertype, securitytype, securitysubtype,
               sharetype, primaryexch, conditionaltype, tradingstatusflg, siccd
        from crsp_a_stock.msf_v2
        where mthcaldt >= '{year}-01-01'
          and mthcaldt < '{next_year}-01-01'
