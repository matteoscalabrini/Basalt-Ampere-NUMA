// src/models/mistral5/kernels/gdp_conv_segs_parity.inc - 4-tap vectorized gdp_conv_prep_segs (1-row in-place, seg_of,
// unaligned fallback) and copy_rows_to_ptrs parity (kernels_parity.cpp).
    {
        const int r0[3] = {0, 1, 5}, rn[3] = {1, 4, R - 5};
        std::vector<uint8_t> seg_of_h((size_t) R);
        for (int k = 0; k < 3; ++k)
            for (int r = 0; r < rn[k]; ++r) seg_of_h[(size_t) (r0[k] + r)] = (uint8_t) k;
        uint8_t* d_seg_of = nullptr;
        cudaMalloc((void**) &d_seg_of, seg_of_h.size());
        cudaMemcpy(d_seg_of, seg_of_h.data(), seg_of_h.size(), cudaMemcpyHostToDevice);
        for (int use_map = 0; use_map < 2; ++use_map) {
            GdpSeg sg_h[3];
            std::vector<void*> own;
            std::vector<float*> refs;
            float* d_abin = dev(ab);
            float* ref_st0 = zeros<float>((size_t) (s.conv - 1) * C);
            cudaMemcpy(ref_st0, d_st0, (size_t) (s.conv - 1) * C * 4, cudaMemcpyDeviceToDevice);
            for (int k = 0; k < 3; ++k) {
                const int pad = k == 2 ? 1 : 0;   // force unaligned fallback on segment 2
                float *st_r = zeros<float>((size_t) (s.conv - 1) * C + pad), *in_r = zeros<float>((size_t) rn[k] * C + pad),
                      *cv_r = zeros<float>((size_t) rn[k] * C + pad), *abk = zeros<float>((size_t) rn[k] * ABW),
                      *rin = zeros<float>((size_t) rn[k] * C), *rcv = zeros<float>((size_t) rn[k] * C),
                      *rab = dev(std::vector<float>(ab.begin() + (size_t) r0[k] * ABW, ab.begin() + (size_t) (r0[k] + rn[k]) * ABW));
                cudaMemcpy(st_r + pad, d_st0, (size_t) (s.conv - 1) * C * 4, cudaMemcpyDeviceToDevice);
                sg_h[k] = GdpSeg{st_r + pad, in_r + pad, cv_r + pad, abk, nullptr, nullptr, r0[k], rn[k]};
                gdp_conv_prep(d_proj + (size_t) r0[k] * ld, ld, d_w, d_st0, rn[k], s, rcv, rin, rab, ABW, d_al, d_dt, nullptr);
                if (k == 0) gdp_conv_commit(rin, C, 0, ref_st0, 1, 1, s, nullptr);
                refs.insert(refs.end(), {rin, rcv, rab});
                own.insert(own.end(), {st_r, in_r, cv_r, abk, rin, rcv, rab});
            }
            GdpSeg* d_sg = nullptr; cudaMalloc((void**) &d_sg, sizeof sg_h); cudaMemcpy(d_sg, sg_h, sizeof sg_h, cudaMemcpyHostToDevice);
            gdp_conv_prep_segs(d_proj, ld, d_w, R, s, d_abin, ABW, d_al, d_dt, d_sg, 3, GdpOff{}, nullptr, use_map ? d_seg_of : nullptr);
            bool same = host(sg_h[0].conv_state, (size_t) (s.conv - 1) * C) == host(ref_st0, (size_t) (s.conv - 1) * C);
            const auto untouched = host(sg_h[0].rec_in, (size_t) C);
            for (float v : untouched) same = same && v == 0.f;   // 1-row segment skips dead rec_in write
            for (int k = 0; k < 3; ++k) {
                if (rn[k] > 1) same = same && host(sg_h[k].rec_in, (size_t) rn[k] * C) == host(refs[3 * k], (size_t) rn[k] * C);
                same = same && host(sg_h[k].rec_conv, (size_t) rn[k] * C) == host(refs[3 * k + 1], (size_t) rn[k] * C) &&
                       host(sg_h[k].rec_ab, (size_t) rn[k] * ABW) == host(refs[3 * k + 2], (size_t) rn[k] * ABW);
            }
            expect(same, use_map ? "gdp_conv_prep_segs v4 + 1-row in-place + seg_of bitwise"
                                 : "gdp_conv_prep_segs v4 + 1-row in-place (null seg_of) bitwise");
            own.insert(own.end(), {(void*) d_sg, (void*) d_abin, (void*) ref_st0});
            for (void* p : own) cudaFree(p);
        }
        cudaFree(d_seg_of);
        // copy_rows_to_ptrs: aligned + unaligned destinations
        const int W = 516, NR = 5;
        std::vector<float> src_h((size_t) NR * W);
        for (size_t i = 0; i < src_h.size(); ++i) src_h[i] = (float) (i * 13 % 997) * 0.01f - 5.f;
        float* d_src = dev(src_h);
        float* dst_buf = zeros<float>((size_t) NR * (W + 3));
        std::vector<float*> ptrs_h((size_t) NR);
        for (int r = 0; r < NR; ++r) ptrs_h[(size_t) r] = dst_buf + (size_t) r * (W + 3) + (r % 2);
        float** d_ptrs = nullptr; cudaMalloc((void**) &d_ptrs, (size_t) NR * sizeof(float*));
        cudaMemcpy(d_ptrs, ptrs_h.data(), (size_t) NR * sizeof(float*), cudaMemcpyHostToDevice);
        copy_rows_to_ptrs(d_src, d_ptrs, NR, W, nullptr);
        bool cp_ok = true;
        for (int r = 0; r < NR; ++r) {
            const auto got = host(ptrs_h[(size_t) r], (size_t) W);
            cp_ok = cp_ok && std::equal(got.begin(), got.end(), src_h.begin() + (size_t) r * W);
        }
        expect(cp_ok, "copy_rows_to_ptrs (aligned + unaligned) bitwise");
        cudaFree(d_ptrs); cudaFree(dst_buf); cudaFree(d_src);
    }
