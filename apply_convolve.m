function outarray = apply_convolve(inarray, filterbank, biasvals)
    % Applies convolution with filter bank and bias
    % inarray: NxMxD1
    % filterbank: RxCxD1xD2, biasvals: D2
    [N, M, D1] = size(inarray);
    [R, C, ~, D2] = size(filterbank);
    outarray = zeros(N, M, D2);
    for l = 1:D2
        total = double(zeros(N, M));
        for k = 1:D1
            filter = filterbank(:,:,k,l);
            total = total + imfilter(inarray(:,:,k), filter, 'conv', 'same');
        end
        outarray(:,:,l) = total + biasvals(l);
    end
end

