// src/models/mistral5/kernels/gdp_conv_segs_parity.inc - 4-tap vectorized gdp_conv_prep_segs parity (kernels_parity.cpp).
    {   // 4-tap vectorized gdp_conv_prep_segs: 1-row, multi-row, and unaligned fallback
        const int r0[3] = {0, 1, 5}, rn[3] = {1, 4, R - 5};
        GdpSeg sg_h[3];
        std::vector<void*> own;
        std::vector<float*> refs;
        float* d_abin = dev(ab);
        for (int k = 0; k < 3; ++k) {
            const int pad = k == 2 ? 1 : 0;
            float *st_r = zeros<float>((size_t) (s.conv - 1) * C + pad), *in_r = zeros<float>((size_t) rn[k] * C + pad),
                  *cv_r = zeros<float>((size_t) rn[k] * C + pad), *abk = zeros<float>((size_t) rn[k] * ABW),
                  *rin = zeros<float>((size_t) rn[k] * C), *rcv = zeros<float>((size_t) rn[k] * C),
                  *rab = dev(std::vector<float>(ab.begin() + (size_t) r0[k] * ABW, ab.begin() + (size_t) (r0[k] + rn[k]) * ABW));
            cudaMemcpy(st_r + pad, d_st0, (size_t) (s.conv - 1) * C * 4, cudaMemcpyDeviceToDevice);
            sg_h[k] = GdpSeg{st_r + pad, in_r + pad, cv_r + pad, abk, nullptr, nullptr, r0[k], rn[k]};
            gdp_conv_prep(d_proj + (size_t) r0[k] * ld, ld, d_w, d_st0, rn[k], s, rcv, rin, rab, ABW, d_al, d_dt, nullptr);
            refs.insert(refs.end(), {rin, rcv, rab});
            own.insert(own.end(), {st_r, in_r, cv_r, abk, rin, rcv, rab});
        }
        GdpSeg* d_sg = nullptr; cudaMalloc((void**) &d_sg, sizeof sg_h); cudaMemcpy(d_sg, sg_h, sizeof sg_h, cudaMemcpyHostToDevice);
        gdp_conv_prep_segs(d_proj, ld, d_w, R, s, d_abin, ABW, d_al, d_dt, d_sg, 3, GdpOff{}, nullptr);
        bool same = true;
        for (int k = 0; k < 3; ++k)
            same = same && host(sg_h[k].rec_in, (size_t) rn[k] * C) == host(refs[3 * k], (size_t) rn[k] * C) &&
                   host(sg_h[k].rec_conv, (size_t) rn[k] * C) == host(refs[3 * k + 1], (size_t) rn[k] * C) &&
                   host(sg_h[k].rec_ab, (size_t) rn[k] * ABW) == host(refs[3 * k + 2], (size_t) rn[k] * ABW);
        expect(same, "gdp_conv_prep_segs v4 (1-row + multi-row + unaligned fallback) bitwise");
        own.insert(own.end(), {(void*) d_sg, (void*) d_abin});
        for (void* p : own) cudaFree(p);
    }
