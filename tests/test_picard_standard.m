% picard(X, 'mode', 'standard') on simulated data, one check per problem of
% issue #77: overflow of det(W), and rejected steps that were applied.
clear
addpath('../matlab_octave/')
rng(0);
amari = @(P) (sum(sum(abs(P), 2) ./ max(abs(P), [], 2) - 1) + ...
    sum(sum(abs(P), 1) ./ max(abs(P), [], 1) - 1)) / (2 * size(P, 1) * (size(P, 1) - 1));

% 1. Tiny data, so W is huge: |det(W)| is about 1e9^40 = 1e360, above realmax (1.8e308)
%    (picard warns about the rank here, because its threshold is absolute)
N = 40;
A = 1e-9 * randn(N);
X = A * laplace_rnd([N 3000]);
[~, W] = picard(X, 'mode', 'standard', 'whiten', false, 'maxiter', 200, 'tol', 1e-6);
assert(all(isfinite(W(:))), 'W is not finite when det(W) overflows');
fprintf('Amari index with det(W) > realmax: %.4f\n', amari(W * A));
assert(amari(W * A) < 0.05, 'the sources are not separated when det(W) overflows');

% 2. Huge data, so the gradient is huge and every step tried is too long. Nothing is
%    separated: picard must return its start, W = identity, and warn about it.
N = 5;
X = 1e4 * randn(N) * laplace_rnd([N 2000]);
lastwarn('');
[Y, W] = picard(X, 'mode', 'standard', 'whiten', false);
assert(isequal(W, eye(N)) && isequal(Y, X), 'a rejected step was applied');
assert(~isempty(strfind(lastwarn, 'without converging')), 'no warning that Picard did not converge');
fprintf('test_picard_standard passed\n');
