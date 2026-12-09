%% STRANGE_MLR_reconv.m
% =========================================================================
% STRANGE MLR Isotopologue Spectrum Reconstruction, Window Stitching & Visualization Script
%
% Usage Notes:
%   1. This script depends on base workspace variables from STRANGE_FFT.m (e.g., mz_min, resolution),
%      but does NOT depend on workspace variables from STRANGE_MLR_calc.m. Saved 'res<offset>.txt' files
%      can be re-plotted anytime by running STRANGE_FFT.m (Sections 1–5) followed directly by this script.
%   2. Ensure the directory containing the 'res<offset>.txt' files (e.g., a dedicated 'res' folder, or 'bin'
%      if generated in-place) is set as the Current Folder or added to the MATLAB Path.
% =========================================================================

% [Section 1] MLR reconstruction parameter setup (Typical runtime: < 1 min)
% Enter the exact same parameters used in STRANGE_MLR_calc.m

% Example parameters for AGP (must match STRANGE_MLR_calc.m identically)
charge_min=8;                                                   % Lowest fitted charge state
charge_max=12;                                                  % Highest fitted charge state
mz_lr_charge=[1377,1453;769,1453;389,1225;123,769;123,313];     % Per-charge active [lower, upper] m/z offsets relative to mz_min (for 8+ to 12+)
fit_length=40;                                                  % Width of each fitting window in m/z (Th)
fit_range=123:38:1453;                                          % Starting m/z offsets relative to mz_min (reads res123.txt, res161.txt, ...)
mass_chain=21588;                                               % Unmodified polypeptide backbone molecular mass (Da)
Carbon_chain=967;                                               % Number of carbon atoms in unmodified polypeptide backbone
sigma_iso=0.004;                                                % Single-isotopic peak width SD σ_iso in m/z (Th)

coff={};
for j=1:size(fit_range,2)
    coff{fit_range(j)}=ones(fit_length*resolution,1);
end
for j=2:size(fit_range,2)
    t0=fit_length-fit_range(j)+fit_range(j-1);
    t1=fit_range(j)-fit_range(j-1);
    coff{fit_range(j)}(1:(resolution*t0))=(1:1:(t0*resolution))./(t0*resolution+1);
    coff{fit_range(j-1)}((t1*resolution+1):(fit_length*resolution))=((t0*resolution):-1:1)./(t0*resolution+1);
end


%%
% [Section 2] Reconstruct and plot stitched isotopologue-resolved m/z and mass distributions for each charge state (Typical runtime: < 1 min)
% Ensure the directory containing 'res<offset>.txt' files is set as Current Folder or on MATLAB Path; no extra inputs required

res_deconv_charge={};
for i=charge_min:charge_max
    res_deconv_charge{i}=zeros(size(mz,2),1);
end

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

    spec=readmatrix(['res',num2str(ii),'.txt']);
    for j=1:size(charge_range,2)
        res_deconv_charge{charge_range(j)}((ii*resolution+1):((ii+fit_length)*resolution))=res_deconv_charge{charge_range(j)}((ii*resolution+1):((ii+fit_length)*resolution))+conv(spec(((j-1)*fit_length*resolution+1):((j)*fit_length*resolution)),pdf_charge{charge_range(j)},'same').*coff{ii};
    end
end
for i=charge_min:charge_max
    figure
    plot(mz(1,:),res_deconv_charge{i})
end

for i=charge_min:charge_max
    figure
    plot(mz(1,:)*i-i,res_deconv_charge{i})
end



%%
% [Section 3] (Optional) Plot un-stitched raw reconstructed spectra for individual windows overlaid (Typical runtime: < 1 min)
% Useful for inspecting cross-window consistency across the 2 m/z overlap regions prior to stitching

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
        %覆盖范围平均值-4到+5倍标准差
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

    spec=readmatrix(['res',num2str(ii),'.txt']);
    for j=1:size(charge_range,2)
        figure(charge_range(j))
        hold on
        plot(mz(1,(ii*resolution+1):((ii+fit_length)*resolution)).*charge_range(j)-charge_range(j),conv(spec(((j-1)*fit_length*resolution+1):((j)*fit_length*resolution)),pdf_charge{charge_range(j)},'same'));
        %plot(mz(1,(ii*resolution+1):((ii+fit_length)*resolution)).*charge_range(j)-charge_range(j),spec(((j-1)*fit_length*resolution+1):((j)*fit_length*resolution)));
    end
end
