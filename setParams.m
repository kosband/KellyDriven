function p = setParams(sigB, reset, pLo, skew, kurt)
% set params for 2-state or 3-state model
%   input: sigB  Brownian volatility, reset  reset rate 
%   input: pLo  prob low drift, skew []  skewness, kurt []  kurtosis
%   output: p [struct]  preceding + varLT,mu,timePref,CRRA + quiet=true 
VARLT=0.015; MU=0.02; TIMEPREF=0.01; CRRA=2.0;
p = struct('sigB',sigB, 'reset',reset, 'pLo',pLo, 'varLT',VARLT, ...
                'mu',MU, 'timePref',TIMEPREF, 'CRRA',CRRA, 'quiet',true);
p.sigD = sqrt(0.5 * reset * (VARLT - sigB^2));
if nargin < 4
   [p.X, p.piX, p.skew] = twoPointDist(MU, p.sigD, pLo); return;
end
p.skew = skew;
if nargin < 5    
    p.pLo = 0.5 + 0.5 * skew / sqrt(skew^2 + 4);
    if abs(p.pLo - pLo) > 5E-5
        fprintf('pLo revised to %.4f to match skewness\n', p.pLo)
    end
    [p.X, p.piX] = twoPointDist(MU, p.sigD, p.pLo);
else
    [p.X,p.piX,p.pLo,p.kurt] = threePointDist(MU,p.sigD,pLo,skew,kurt);
end