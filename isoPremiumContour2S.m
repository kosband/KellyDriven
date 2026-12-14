function contour = isoPremiumContour2S(sigB, target)
% Iso-premium contour for the 2-state model, with reset as the independent
% variable: for each reset, find the probLo at which meanRP = target.
%   input:  sigB  Brownian dividend volatility [otherwise use setParams)
%           target mean risk premium as a decimal (e.g. 0.055 = 550 bps)
%   output: contour (table) reset,probLo,skew,meanRP,crisisMonths,yrsBetween
%                   probLo = NaN where no root lies in [PLOMIN, PLOMAX]
% At fixed reset, meanRP falls steadily as probLo rises, so solveMonotone
% (safeguarded secant on log(probLo)) fsinds each root, seeded with the
% previous root and slope; each premium solve warm-started from the last.
% Crisis indicators: mean crisis length 12/(reset*(1-probLo)) months; mean
% time between crises 1/(reset*probLo) years.
PLOMIN=0.001; PLOMAX=0.1; ZLO=log(PLOMIN); ZHI=log(PLOMAX);
NRESET=100; RESET=logspace(log10(0.04),log10(12),NRESET)';
[piLo, meanRP] = deal(NaN(NRESET, 1));
[zSeed, slope, Rlast] = deal([]);  
nCalls = 0;
for k = 1:NRESET
    [z, mrp, slope] = solveMonotone(@(zz) meanRPat(exp(zz), RESET(k)), ...
                                        target, ZLO, ZHI, zSeed, slope);
    if z == ZLO || z == ZHI, continue; end      % pinned at bound: no root
    [zSeed, piLo(k), meanRP(k)] = deal(z, exp(z), mrp);
end
skew = (2 * piLo - 1) ./ sqrt(piLo .* (1 - piLo));   % for reference
crisisMonths = 12 ./ (RESET .* (1 - piLo));
yrsBetween = 1 ./ (RESET .* piLo);
contour = table(RESET, piLo, skew, meanRP, crisisMonths, yrsBetween, ...
    'VariableNames',{'reset','probLo','skew','meanRP','crisisMonths','yrsBetween'});
fprintf('%d of %d resets have a root in [%g, %g]; %d solver calls\n', ...
        nnz(~isnan(piLo)), NRESET, PLOMIN, PLOMAX, nCalls);
figure; loglog(RESET, piLo); xlim([RESET(1), RESET(end)]);
grid on; xlabel('reset rate'); ylabel('probLo');
[maxPiLo, i] = max(piLo);
fprintf('Peak probLo near %.5f at reset %.4f\n', maxPiLo, RESET(i));

    function mrp = meanRPat(pLo, reset)
    % meanRP at (probLo, reset), warm-started from the previous solve
    q = setParams(sigB, reset, pLo);
    [~, mrp, Rlast] = value2S_FD_LCH(q, Rlast);
    nCalls = nCalls + 1;
    end
end