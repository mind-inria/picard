% eeg_picard(EEG, ...): the options have the effect they ask for (compared with
% picard_python_port called directly), and the others give a warning or an error.
clear
addpath('../matlab_octave/')
rng(0);
% Simulated data (not a recording): 6 Laplace sources, randomly mixed
T = 5000;
EEG.data = randn(6) * laplace_rnd([6 T]);
EEG.pnts = T;
EEG.trials = 1;
run_ica = @(varargin) eeg_picard(EEG, 'verbose', false, varargin{:});

% mode
[K, W] = picard_python_port(EEG.data, 'verbose', false);
standard = run_ica();
assert(isequal(standard.icaweights, W * K));
out = run_ica('mode', 'standard');
assert(isequal(out.icaweights, standard.icaweights));
[K, W] = picard_python_port(EEG.data, 'ortho', true, 'verbose', false);
out = run_ica('Mode', 'ortho');
assert(isequal(out.icaweights, W * K), '''mode'', ''ortho'' did not run Picard-O');
out = run_ica('ortho', true);
assert(isequal(out.icaweights, W * K));

% pca and n_components
[K, W] = picard_python_port(EEG.data, 'n_components', 4, 'verbose', false);
for name = {'pca', 'PCA', 'n_components'}
    out = run_ica(name{1}, 4);
    assert(isequal(out.icaweights, W * K), '%s did not give 4 components', name{1});
    assert(isequal(size(out.icaact), [4 T]) && isequal(size(out.icawinv), [6 4]));
end

% maxiter
[K, W] = picard_python_port(EEG.data, 'max_iter', 3, 'verbose', false);
assert(~isequal(standard.icaweights, W * K));
for name = {'maxiter', 'max_iter'}
    out = run_ica(name{1}, 3);
    assert(isequal(out.icaweights, W * K), '%s had no effect', name{1});
end

% what picard_python_port already does: no effect, no warning
lastwarn('');
out = run_ica('python_defaults', true, 'whiten', true, 'distribution', 'logcosh', ...
    'renormalization', 'pythonlike');
assert(isempty(lastwarn) && isequal(out.icaweights, standard.icaweights));

% ignored with a warning
ignored = {'distribution', 'logistic'; 'renormalization', 'original'};
for i = 1:size(ignored, 1)
    lastwarn('');
    out = run_ica(ignored{i, :});
    assert(~isempty(strfind(lastwarn, ['ignores ''' ignored{i, 1}])), 'no warning for %s', ignored{i, 1});
    assert(isequal(out.icaweights, standard.icaweights));
end

% errors: options, and what the message must contain
wrong = {{'mode', 'other'}, 'Wrong ICA mode'; {'python_defaults', false}, 'picard.m'; ...
         {'whiten', false}, 'picard.m'; {'max_iterations', 3}, 'unknown'; {'maxiter'}, 'even number'};
for i = 1:size(wrong, 1)
    message = '';
    try
        run_ica(wrong{i, 1}{:});
    catch e
        message = e.message;
    end
    assert(~isempty(strfind(message, wrong{i, 2})), 'no error for %s', wrong{i, 1}{1});
end
fprintf('test_eeg_picard_options passed\n');
