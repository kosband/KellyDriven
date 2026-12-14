function [X, piX, skew] = twoPointDist(meanVal, stdDev, piLo)
% calculate two point distribution generating mean,std dev, and skewness
%   input: meanVal mean value, stdDev standard dev, piLo  piLo
%   output: X (1 x 2)  x values ascending,  piX (1 x 2) stationary probs
piX(1) = piLo;
[piX(2), piHi] = deal(1 - piLo);
X(1) = -sqrt(piHi / piLo) * stdDev + meanVal;
X(2) =  sqrt(piLo / piHi) * stdDev + meanVal;
skew = (piLo - piHi) / sqrt(piLo * piHi);