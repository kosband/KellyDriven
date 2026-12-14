function phi = stationaryDist2S(info, probHi, probGrid)
% Stationary weights of belief p = P(high drift) on any increasing probGrid
% exact density f(p) ~ p^(2a-2b-2) (1-p)^(2b-2a-2) exp(-2a/p - 2b/(1-p))
% times local spacing; a = probHi/info, b = (1-probHi)/info
%   input: info  = (driftHi - driftLo)^2 /sigB^2 / reset
%   input: probHi  stationary prob(driftHi),  probGrid (N x 1) increasing
%   output: phi (N x 1)  stationary weights summing to 1
p = max(min(probGrid, 1 - 1E-10), 1E-10);
[a, b] = deal(probHi/info, (1 - probHi)/info);
term = (a - b - 1) * log(p) + (b - a - 1) * log(1 - p) - a./p - b./(1 - p);
logPhi = 2 * term + log(gradient(probGrid));
phi = exp(logPhi - max(logPhi));  
phi = phi/sum(phi);