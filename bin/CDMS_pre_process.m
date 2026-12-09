function data = CDMS_pre_process(file_path,int_min,MSresolution,times_FWHM)
[n,it,scan,rt,id1,id2,mz,intensity,massRange]=read_mzml_mex(file_path);
it=it./1000;
%it=ones(1,n);
mz_res=cell(1,n);
intensity_res=cell(1,n);
id3=zeros(2,n);
ion_count=0;
ion_count0=0;
for i=1:n
    if id2(i)>id1(i)
        range=id1(i):id2(i);
        idx=intensity(range)>=(int_min/it(i));
        selected=range(idx);
        mz0=mz(selected);
        if size(mz0,2)>1
            int0=intensity(selected).*it(i);
            diff0=diff(mz0);
            idx2=diff0>=(sqrt(mz0(1:(end-1))).*mz0(1:(end-1))./MSresolution./20)*times_FWHM;
            idx3=[idx2(1),idx2(1:end-1)&idx2(2:end),idx2(end)];
            mz_res{i}=mz0(idx3);
            intensity_res{i}=int0(idx3);
            ion_count0=size(mz_res{i},2);
            id3(1,i)=ion_count+1;
            ion_count=ion_count+ion_count0;
            id3(2,i)=ion_count;
        else
            mz_res{i}=[];
            intensity_res{i}=[];
            id3(1,i)=ion_count+1;
            id3(2,i)=ion_count;
        end
    else
        mz_res{i}=[];
        intensity_res{i}=[];
        id3(1,i)=ion_count+1;
        id3(2,i)=ion_count;
    end
end
data=zeros(ion_count,3);
for i=1:n
    data(id3(1,i):id3(2,i),1)=mz_res{i};
    data(id3(1,i):id3(2,i),2)=intensity_res{i};
    data(id3(1,i):id3(2,i),3)=rt(i)/60;
end



end
