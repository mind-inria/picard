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
    assert(isequal(out.icachansind, 1:6) && isequal(size(out.icaact), [4 T]));
    assert(isequal(out.icaact, out.icaweights * out.icasphere * EEG.data));
    assert(max(max(abs(out.icaweights * out.icawinv - eye(4)))) < 1e-10);
end

% maxiter
[K, W] = picard_python_port(EEG.data, 'max_iter', 3, 'verbose', false);
assert(~isequal(standard.icaweights, W * K));
for name = {'maxiter', 'max_iter'}
    out = run_ica(name{1}, 3);
    assert(isequal(out.icaweights, W * K), '%s had no effect', name{1});
end

% other options of picard_python_port
others = {'extended', true; 'w_init', 'random'; 'w_init', 2 * eye(6); 'tol', 1e-2; 'm', 1; ...
          'lambda_min', 1; 'ls_tries', 1; 'centering', false};
for i = 1:size(others, 1)
    [K, W] = picard_python_port(EEG.data, others{i, :}, 'verbose', false);
    assert(~isequal(standard.icaweights, W * K), '%s: value without effect, not a test', others{i, 1});
    out = run_ica(others{i, :});
    assert(isequal(out.icaweights, W * K), '%s had no effect', others{i, 1});
end

% default values
defaults = {'pca', 0; 'n_components', 0; 'pca', []; 'maxiter', []; 'w_init', []};
for i = 1:size(defaults, 1)
    out = run_ica(defaults{i, :});
    assert(isequal(out.icaweights, standard.icaweights), '%s: not the default', defaults{i, 1});
end

% what picard_python_port already does: no effect, no warning
lastwarn('');
out = run_ica('python_defaults', true, 'whiten', true, 'distribution', 'logcosh', ...
    'renormalization', 'pythonlike');
assert(isempty(lastwarn) && isequal(out.icaweights, standard.icaweights));

% done by picard.m, with the options of the PICARD 2.0 plugin
others = {{'whiten', false}, {'python_defaults', false}, {'whiten', 0, 'mode', 'ortho'}, ...
          {'python_defaults', false, 'maxiter', 3}, {'Python_defaults', false, 'pca', 4}, ...
          {'python_defaults', false, 'distribution', 'logcosh', 'renormalization', 'pythonlike'}};
for i = 1:length(others)
    [~, W] = picard(EEG.data, 'python_defaults', true, 'mode', 'standard', others{i}{:});
    lastwarn('');
    out = run_ica(others{i}{:});
    assert(isequal(out.icaweights, W) && isempty(strfind(lastwarn, 'ignores')), 'call %d: not picard.m', i);
    assert(isequal(size(out.icaact), [size(W, 1) T]));
end

for value = {0, []}
    out = run_ica('python_defaults', false, 'pca', value{1});
    [~, W] = picard(EEG.data, 'mode', 'standard');
    assert(isequal(out.icaweights, W), 'pca: not all components');
end

% ignored with a warning
ignored = {'distribution', 'logistic'; 'renormalization', 'original'};
for i = 1:size(ignored, 1)
    lastwarn('');
    out = run_ica(ignored{i, :});
    assert(~isempty(strfind(lastwarn, ['ignores ''' ignored{i, 1}])), 'no warning for %s', ignored{i, 1});
    assert(isequal(out.icaweights, standard.icaweights));
end

% errors: options, and what the message must contain
wrong = {{'mode', 'other'}, 'Wrong ICA mode'; {'python_defaults', []}, 'true or false'; ...
         {'whiten', 'off'}, 'true or false'; {'pca', -1}, 'between 1 and'; ...
         {'pca', 7}, 'between 1 and'; {'python_defaults', false, 'pca', -1}, 'between 1 and'; ...
         {'whiten', false, 'w_init', 'random'}, 'must be a matrix'; ...
         {'max_iterations', 3}, 'unknown'; {'maxiter'}, 'even number'};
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
