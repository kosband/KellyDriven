function [xBest, fBest, slope] = solveMonotone(f,target,xLo,xHi,x0,slope0)
% Return x with abs(f(x)-target) <= tol, or else the x on [xLo,xHi] whose
% f(x) comes closest to target; f must be monotone (rising or falling)
%   input:  f  continuous function,  target  target value
%           xLo  lower bound on x,  xHi  upper bound on x
%           x0     (optional) seed, e.g. a nearby solution
%           slope0 (optional) estimate of df/dx near x0
%   output: xBest  best x,  fBest = f(xBest)
%           slope  secant slope of f near xBest (a seed for the next call)
% Safeguarded secant: steps are clamped to [xLo,xHi]; a step that leaves 
% the bracket is replaced by bisection. A step clamped back onto current 
% point means the target lies beyond a bound. Each point evaluated once.
RELTOL=1E-4; tol = RELTOL * abs(target);
if nargin < 6, slope0 = []; end
if nargin < 5 || isempty(x0), x0 = 0.5 * (xLo + xHi); end
xa = min(max(x0, xLo), xHi);
fa = f(xa) - target;
slope = slope0;
if isempty(slope) || ~isfinite(slope) || slope == 0
    h = 0.02 * (xHi - xLo);
    if xa + h > xHi, h = -h; end
    slope = (f(xa + h) - target - fa) / h;   % one probe for a slope
end
[xNeg, xPos] = deal(NaN);   % latest points below / above target;
                            % NaN until seen, so no bisection before then
for step = 1:30
    if fa < 0, xNeg = xa; else, xPos = xa; end
    xb = min(max(xa - fa / slope, xLo), xHi);
    if (xb - xNeg) * (xb - xPos) >= 0
        xb = 0.5 * (xNeg + xPos);     % secant left the bracket: bisect
    end
    if xb == xa, break; end           % pinned at a bound: out of reach
    fb = f(xb) - target;
    slope = (fb - fa) / (xb - xa);
    xa = xb; 
    fa = fb;
    if abs(fa) <= tol, break; end
end
xBest = xa; 
fBest = fa + target;
end