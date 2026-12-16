function [gDiv, gEarn, yrs, info] = loadDivEarnShiller(file)
% Annual real log growth of S&P dividends and earnings from Shiller monthly
% ie_data.xls (sheet 'Data'). Monthly D and E are 12-month totals linearly
% interpolated between yearly figures (early years) or between rolling
% 4-quarter totals (later years). December is an interpolation knot in both
% regimes, so its value is the calendar-year total; dividing by year's mean
% CPI gives real annual averages, whose log growth is returned. Internal
% checks count knots (slope changes beyond 4-decimal rounding) to confirm.
%   input:  file [] path to ie_data.xls; prompts if omitted
%   output: gDiv, gEarn (nYrs x 1) annual real log growth; yrs (nYrs x 1)
%           info.decKnot (1 x 2) share of years with December knot, D and E
%           info.qtrFrom (1 x 2) first year of quarterly knots, D and E
if nargin < 1 || isempty(file)
    [f, p] = uigetfile('*.xls;*.xlsx', 'Select Shiller ie_data.xls'); 
    file = fullfile(p, f);
end
c = readcell(file, 'Sheet', 'Data');
h = find(any(strcmp(c, 'CPI'), 2), 1);         % header row
X = c(h+1:end, cellfun(@(s) find(strcmp(c(h,:), s), 1), {'Date','D','E','CPI'}));
X(~cellfun(@(x) isnumeric(x) && isscalar(x), X)) = {NaN}; 
X = cell2mat(X);
X = X(~isnan(X(:,1)), :);
yr = floor(X(:,1)); 
mo = round(100*(X(:,1) - yr)); 
Y = unique(yr); 
iy = yr - Y(1) + 1;
dec = (mo == 12); 
nom = NaN(numel(Y), 2); 
nom(iy(dec), :) = X(dec, 2:3);
cpi = accumarray(iy, X(:,4), [], @mean, NaN);
full = accumarray(iy, 1) == 12 & all(~isnan(nom), 2) & ~isnan(cpi);
for j = 1:2               % knot checks on D (j = 1) and E (j = 2)
    V = X(:,j+1); 
    k = [false; abs(diff(V,2)) > 2.1e-4 + 1e-6*abs(V(2:end-1)); false];
    dk = accumarray(iy, k & dec) > 0; 
    info.decKnot(j) = mean(dk(find(full, nnz(full)-1)));
    q = accumarray(iy, k & ismember(mo, [3 6 9])) >= 2; 
    q = q(full); 
    Yf = Y(full);
    % misfits if switch at each year
    cost = cumsum([0; q(1:end-1)]) + flipud(cumsum(flipud(~q)));   
    [~, i] = min(cost); 
    info.qtrFrom(j) = Yf(i);
end
assert(all(diff(Y(full)) == 1), 'complete years are not contiguous');
g = diff(log(nom(full,:)./cpi(full))); 
gDiv = g(:,1); 
gEarn = g(:,2);
yrs = Y(full); 
yrs = yrs(2:end);
fprintf('Dec knots: D %.2f, E %.2f; quarterly from D %d, E %d\n', ...
            info.decKnot, info.qtrFrom);
fprintf('Dividends -> Mean: %.4f, Std: %.4f\n', mean(gDiv), std(gDiv));
fprintf('Earnings  -> Mean: %.4f, Std: %.4f\n', mean(gEarn), std(gEarn));