% STRANGE_MLR_calc.m
% =========================================================================
% STRANGE Multivariate Linear Regression (MLR / NNLS) Isotopologue-Resolved Fitting Script
%
% Prerequisites & Important Notes:
%   1. Run this script directly in the 'bin' folder after completing STRANGE_FFT.m WITHOUT clearing
%      workspace variables (do NOT execute 'clear').
%   2. Upon completing each window, the program outputs a file named 'res<offset>.txt' in the current directory,
%      where <offset> is the corresponding starting offset value in fit_range,
%      enabling downstream plotting in STRANGE_MLR_reconv.m without re-running the fitting.
% =========================================================================

% [Section 1] Gaussian pre-smoothing of the super-resolution m/z spectrum (Typical runtime: < 1 min)
% Enter the standard deviation σ for Gaussian smoothing (recommended: ~0.7 * sigma_iso)

res_mz=0.003;               % Gaussian smoothing σ in m/z (Th);

pdf0 = makedist('Normal','mu',0,'sigma',res_mz);
pdf1=pdf(pdf0,(-res_mz*10):1/2000:(res_mz*10));
mz_conv=conv(mz(2,:),pdf1,'same')/2000;

%%
% [Section 2] Windowed MLR fitting (Typical runtime: ~10–30 min per 40 m/z window on GPU; several to >10 h full spectrum)
% Enter charge range, per-charge active m/z offset bounds, window width, window start offsets, and polypeptide backbone parameters

% Example parameters for AGP (paired with mz_min = 3000 in STRANGE_FFT.m)
charge_min=8;                                                   % Lowest charge state included in joint MLR fitting
charge_max=12;                                                  % Highest charge state included in joint MLR fitting
mz_lr_charge=[1377,1453;769,1453;389,1225;123,769;123,313];     % Active [lower, upper] m/z offsets RELATIVE to mz_min (actual_mz - mz_min, in Th) for each charge state;
                                                                % Row count must equal charge_max - charge_min + 1 (here sequentially for 8+, 9+, 10+, 11+, 12+)
fit_length=40;                                                  % Width of each individual fitting window in m/z (Th); default: 40
fit_range=123:38:1453;                                          % Starting m/z offsets (RELATIVE to mz_min, in Th) for sequential windows;
                                                                % Step 38 (= fit_length - 2) leaves a 2 m/z overlap; outputs are saved as res123.txt, res161.txt, ...
mass_chain=21588;                                               % Average molecular mass of the unmodified polypeptide backbone in Da (glycan-free; glycan carbon defaults to 46%)
Carbon_chain=967;                                               % Number of carbon atoms in the unmodified polypeptide backbone formula
sigma_iso=0.004;                                                % Single-isotopic peak width SD σ_iso in m/z (Th), converted from reference Gaussian FWHM via σ = FWHM / 2.3548

for ii=fit_range
    charge_range=[];
    for j=charge_min:charge_max
        if (mz_lr_charge(j-charge_min+1,1)<=ii)&&(mz_lr_charge(j-charge_min+1,2)>=ii)
            charge_range=[charge_range,j];
        end
    end
    for j=charge_range
        mass_average=(mz_min+ii+(fit_length/2))*j-j;
        Carbon_count=round(Carbon_chain+(mass_average-mass_chain)*0.46/12);
        pd_iso=makedist('Binomial','N',Carbon_count,'p',0.0111);
        max_iso=round(Carbon_count*0.0111+sqrt(Carbon_count*0.0111*0.9889)*4);
        min_iso=round(Carbon_count*0.0111-sqrt(Carbon_count*0.0111*0.9889)*4);
        pdf_iso=pdf(pd_iso,min_iso:max_iso);
        mz_charge_max=(mass_average+max_iso*1.0034)/j+1.0078;%1H=1.0078,13C-12C=1.0034
        mz_charge_min=(mass_average+min_iso*1.0034)/j+1.0078;
        mz_charge_max=round(mz_charge_max*resolution)/resolution;
        mz_charge_min=round(mz_charge_min*resolution)/resolution;
        mz_charge=mz_charge_min:1/resolution:mz_charge_max;
        pdf_charge{j}=zeros(1,size(mz_charge,2));
        for k=min_iso:max_iso
            pd_charge = makedist('Normal','mu',(mass_average+k*1.0034)/j+1.0078,'sigma',sigma_iso);
            pdf_charge{j}=pdf_charge{j}+pdf(pd_charge,mz_charge)*pdf_iso(k+1-min_iso);
        end
    end

    fout=fopen('data.txt','w');
    fprintf(fout,'%d\n',nnz(charge_range));
    for j=charge_range
        fprintf(fout,'%d\n',nnz(pdf_charge{j}));
    end
    for j=charge_range
        for k=1:nnz(pdf_charge{j})
            fprintf(fout,'%.22e\n',pdf_charge{j}(k));
        end
    end

    fprintf(fout,'%d\n',resolution*fit_length);
    for j=(ii*resolution+1):((ii+fit_length)*resolution)
        fprintf(fout,'%.22e\n',mz_conv(j));
    end

    fclose(fout);
     ii
     charge_range
    system('Deconv_iso.exe');
    movefile('result.txt',['res',num2str(ii),'.txt'])

    % ---------------------------------------------------------------------
    % [Pure-CPU Native MATLAB Fallback Implementation]
    % For machines without an NVIDIA GPU, uncommenting the native MATLAB code below
    % (and commenting out the Deconv_iso.exe call) computes 'out1' via built-in 'lsqnonneg',
    % matching 'result.txt' produced by Deconv_iso.exe.
    % WARNING! Solving a single 40 m/z window on CPU consumes tens of GB of RAM and takes ~half a day (>10 h).
    % Recommended strictly for narrow-window tests!
    % ---------------------------------------------------------------------

    % l1=fit_length*resolution;
    % conv_mtx=[];
    % for i=charge_min:charge_max
    %     conv_core=pdf_charge{i};
    %     conv_core(conv_core<0.01)=0;
    %     x1=idivide(int32(size(conv_core,2)),2);
    %     conv_mtx0 = spdiags(ones(l1,1)*conv_core,double(-x1):(size(conv_core,2)-double(x1)-1),l1,l1);
    %     conv_mtx=[conv_mtx;conv_mtx0];
    % end
    % out1=lsqnonneg(conv_mtx',mz1(2,:)');
    
end
