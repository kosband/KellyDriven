function [X, piX, pLo, kurt] = threePointDist(mu, stdDev, pLo, skew, kurt)
% solves for 3-point probability distribution matching these parameters
%   input: mu,stdDev,pLo  target mean, std dev, probLo
%   input: skew  target skewness, kurt  target kurtosis
%   output: X (1 x 3)  x values ascending,  piX (1 x 3)  stationary probs
%   output: piLo, kurt  might be rewritten if constraints violated
if kurt < skew^2 + 1    % Pearson's theoretical bounds
    kurt = skew^2 + 1;   
    warning('Skewness demands kurtosis raised to %.4f\n', kurt);
end
K = kurt - skew^2 - 1;
p1Max = 0.5 + 0.5 * skew / sqrt(skew^2 + 4);
if pLo > p1Max
   pLo = p1Max;
   warning('Skewness demands pLo lowered to %.4f\n', pLo) 
end
quarticCoef = [1, -2*skew, kurt-3, 2 * skew, kurt - skew^2];
% Solve the exact quartic Quartic(z1) - K/pLo = 0 for lowest real root
r = roots(quarticCoef - [0, 0, 0, 0, K/pLo]);
z1 = min(real(r(imag(r) == 0)));  % Keep the real root below zMax
% Recover z2, z3 and probabilities from z1
% Exact 2x2 moment equations for s1 = z2 + z3 and s2 = z2 * z3 given z1
%   s1 + z1 * s2 = skew - z1
%   (skew - z1) * s1 - s2 = kurt - skew*z1
D = 1 + skew * z1 - z1^2;
s1 = (skew + (kurt - 1) * z1 - skew * z1^2) / D;
s2 = (skew^2 - kurt - skew * z1 + z1^2) / D;
disc = s1^2 - 4 * s2;
z2 = (s1 - sqrt(disc)) / 2;
z3 = (s1 + sqrt(disc)) / 2;
X = mu + stdDev * [z1, z2, z3];
% Exact Lagrange weights
% p1 = (1 + z2 * z3) / ((z1 - z2) * (z1 - z3));  % = pLo
p2 = (1 + z1 * z3) / ((z2 - z1) * (z2 - z3));
p3 = (1 + z1 * z2) / ((z3 - z1) * (z3 - z2));
piX = [pLo, p2, p3];