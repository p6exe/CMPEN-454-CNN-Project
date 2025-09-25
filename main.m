% Main routine for CNN forward pass
load('cifar10testdata.mat');      % loads imageset, trueclass, classlabels
load('CNNparameters.mat');        % loads all filters and biases for layers

numImages = size(imageset, 4);
numClasses = length(classlabels);
confmat = zeros(10, 10);

%iterate through all 10,000 images in cifar10testdata
for i=1:size(imageset,4)
    %iterate through all 18 layers of the network
    %keep track of output array at each layer
    layerResults = cell(1,length(layertypes));
    for j=1:length(layertypes)
        layer = layertypes{j};
        if strcmp(layer,'imnormalize')
            layerResults{j} = apply_imnormalize(imageset(:,:,:,i));
        elseif strcmp(layer,'convolve')
            layerResults{j} = apply_convolve(layerResults{j-1},filterbanks{j},biasvectors{j});
        elseif strcmp(layer,'relu')
            layerResults{j} = apply_relu(layerResults{j-1});
        elseif strcmp(layer,'maxpool')
            layerResults{j} = apply_maxpool(layerResults{j-1});
        elseif strcmp(layer,'fullconnect')
            layerResults{j} = apply_fullconnect(layerResults{j-1},filterbanks{j},biasvectors{j});
        elseif strcmp(layer,'softmax')
            layerResults{j} = apply_softmax(layerResults{j-1});
        end
    end
    %find computed most probable class and true most probable class
    %update confusion matrix accordingly
    classprobvec = squeeze(layerResults{end});
    [~, maxclass] = max(classprobvec);
    confmat(trueclass(i),maxclass) = confmat(trueclass(i),maxclass) + 1;
end

%compute classifier accuracy and print to console
accuracy = trace(confmat)/sum(confmat(:));
fprintf("The matrix accuracy is %0.2f\n", accuracy);

%loading this file defines imrgb and layerResults
load 'debuggingTest.mat'

%sample code to show image and access expected results
figure; imagesc(imrgb); truesize(gcf,[64 64]);
for d = 1:length(layerResults)
    result = layerResults{d};
    fprintf('layer %d output is size %d x %d x %d\n',...
        d,size(result,1),size(result,2), size(result,3));
end

%find most probable class
classprobvec = squeeze(layerResults{end});
[maxprob,maxclass] = max(classprobvec);
%note, classlabels is defined in ’cifar10testdata.mat’
fprintf('estimated class is %s with probability %.4f\n',...
    classlabels{maxclass},maxprob);


disp('Confusion Matrix:');
disp(confmat);

accuracy = sum(diag(confmat)) / sum(confmat(:));
fprintf('Accuracy: %.2f%%\n', accuracy * 100);
