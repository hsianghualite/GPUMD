LSC-IVR 非谐/非线性基准诊断
===========================

记录日期：2026-12-01

范围：在 ``qct`` 分支的 LSC-IVR 热流与 Mori–Zwanzig（MZ）分析实现上，
使用 256 原子 Lennard-Jones 氩体系建立有独立长时参考的非谐基准。本文记录
已完成运行、参考值、当前失败点、复现入口和下一步条件；不修改生产物理模型，
也不把本基准称为量子热导率验证。

结论摘要
--------

1. 300 K、密度约 0.0213 Å\ :sup:`-3` 的 FCC LJ Ar 仍表现出强振荡和有限尺寸
   回复，不适合作为有稳定平台的基准。
2. 120 K、256 原子 LJ Ar 历史滑动参考有重复的迹平均。按正确归一化，
   旧表的 5 ps 积分从 ``0.0806`` 修正为 ``0.2418 W/(m·K)``。新版脚本
   从同一条滑动原点相关曲线计算 Green–Kubo 积分和中点记忆函数。
3. 64 条独立短轨迹没有解析出平台，说明少量固定原点时尾部方差仍过大；
   把同一段 NVE 切成 10 ps 块也不能替代独立母轨迹。
4. 新版按每 2 ps 取一个 5 ps 固定原点窗口，从 30 条 200 ps 母轨迹得到
   2940 个原点。最终平台为 1.53–1.93 ps，得到
   ``0.21334 W/(m·K)`` 的固定原点 MZ 点估计，较独立参考的 5 ps 积分
   ``0.20558 W/(m·K)`` 高 3.77%，满足 5% 点估计目标。
5. 母轨迹级 bootstrap 95% 区间为 ``[0.18720, 0.23548] W/(m·K)``，
   说明 5% 是单次点估计比较，不应解释为统计精度已经优于 5%。

体系与运行设置
--------------

体系：

* 256 原子 FCC Ar，晶格常数 ``a = 5.4 Å``。
* 周期立方盒 ``21.6 × 21.6 × 21.6 Å``，体积 ``10077.696 Å^3``。
* 势文件：``potentials/lj/Ar_10A.txt``。
* LJ 参数：``epsilon = 1.032e-2 eV``，``sigma = 3.405 Å``，
  ``cutoff = 10 Å``。
* 时间步长：``5 fs``。
* 采样温度：``120 K``；NVT 使用 ``nvt_bdp 120 120 100``。

运行模板::

    potential lj.txt
    velocity 120 seed <seed>
    time_step 5
    ensemble nvt_bdp 120 120 100
    dump_thermo 1000
    run 2000
    ensemble nve
    compute 0 10 1 jp jk
    dump_thermo 1000
    run 2000

短轨迹使用 ``run 2000`` 的 NVE 段；长参考轨迹使用 ``run 20000``，
即 100 ps。每条轨迹的 ``compute.out`` 在每 10 步输出一次，时间间隔
``0.05 ps``。

热流单位
--------

``compute jp jk`` 输出的是内部速度单位下的
``jp + jk``。``lsc_thermal.py`` 需要 eV·Å/ps，因此转换必须使用::

    unit_ps = 10.18051e-3
    J_eVA_ps = (jp + jk) / unit_ps

每个输入 CSV 的时间必须从零开始、等间隔，并包含以下头和列::

    # seed=<seed> temperature_K=120 volume_A3=10077.696 log_weight=0
    time_ps,Jx_eVA_ps,Jy_eVA_ps,Jz_eVA_ps

不能把 ``compute_hac`` 直接当作本基准的参考：该输出只包含势能部分；本基准
使用 ``jp + jk`` 的总热流，并用另写的滑动原点后处理计算参考。也不能把内部
速度单位直接写入 CSV，否则参考和 MZ 会差一个固定单位因子。

数据与轨迹
----------

临时工作目录：``/tmp/lsc-lj-bench120.t3eq0e_v/``。

* ``short/<seed>.csv``：64 条独立短轨迹，seeds ``211–274``。
  每条为 10 ps NVT 平衡加 10 ps NVE 生产，200 个电流点。
* ``long/<seed>.csv``：seeds ``301–306``，每条为 10 ps NVT 平衡加
  100 ps NVE 生产，2000 个电流点。
* ``blocks/<trajectory>_<block>.csv``：从 seeds ``301–304`` 的 100 ps
  轨迹切出的 40 个互不重叠 10 ps 片段，各贡献一个固定原点。
* ``mz_*``、``short64_mz_*``、``blocks_mz_*``：MZ 扫描输出。

这些数据在 ``/tmp``，可能被清理；本文保留设置和主要数值，便于在新环境中
重建。参考轨迹 ``305–306`` 与短轨迹/块样本没有共用初始条件。

历史长时参考及归一化修正
------------------------

参考计算使用 seeds ``305–306`` 的 100 ps 长轨迹，先对每条轨迹减去自身时间
平均热流，再做滑动时间原点相关::

    C(t) = <J(0) · J(t)>

旧计算对点积先除以 3，又调用了含 ``1/(3 V k_B T^2)`` 的前置系数。
下表对旧积分乘以 3，并保留旧归一化相关 ``C/C0``。对应的零时点积约
``15.4788 (eV·Å/ps)^2``，即 ``3.973365e-33 (J·m/s)^2``。
下面的历史表由已记录的数字作算术修正，新轨迹结果另列。

.. list-table:: 长时滑动参考
   :header-rows: 1

   * - 时间 (ps)
     - C(t)/C(0)
     - kappa_GK (W/(m·K))
   * - 0.1
     - 0.656
     - 0.0561
   * - 0.2
     - 0.454
     - 0.0921
   * - 0.3
     - 0.309
     - 0.1170
   * - 0.5
     - 0.140
     - 0.1455
   * - 1.0
     - 0.054
     - 0.1719
   * - 2.0
     - 0.0335
     - 0.1983
   * - 3.0
     - 0.0163
     - 0.2085
   * - 5.0
     - 0.0045
     - 0.2418
   * - 8.0
     - -0.0030
     - 0.2346
   * - 10.0
     - -0.0155
     - 0.2133

历史积分随时间明显变化。新版将 5 ps 用作预先指定的比较滞后。相关充分衰减、
积分与记忆函数均收敛后，才能用 ``G_inf = 1 / integral(c)`` 核对渐近值。
固定原点与滑动参考的历史 G 表保留为诊断记录，其旧预处理已无法追溯。

固定原点 MZ 结果
----------------

``lsc_thermal.py`` 的固定原点分析要求每个 seed 的 ``A(0)=J(0)``，对独立
轨迹集合平均后再做中点 Volterra 反演。使用相关窗宽 ``1,3,5`` 扫描：

.. list-table:: 固定原点 MZ 扫描
   :header-rows: 1

   * - 样本
     - plateau 搜索
     - 状态
     - 拒绝原因
   * - 12 条短轨迹
     - ``.5 5 .5``
     - no_resolved_plateau
     - ``nonpos_G=31``，``rsd=49``
   * - 12 条短轨迹
     - ``1 8 1``
     - no_resolved_plateau
     - ``nonpos_G=99``，``rsd=21``
   * - 64 条短轨迹
     - ``.5 5 .5``
     - no_resolved_plateau
     - ``nonpos_G=0``，``rsd=80``
   * - 64 条短轨迹
     - ``1 8 1``
     - no_resolved_plateau
     - ``nonpos_G=0``，``rsd=120``
   * - 40 个 10 ps 块
     - ``.5 5 .5``
     - no_resolved_plateau
     - ``nonpos_G=31``，``rsd=49``
   * - 40 个 10 ps 块
     - ``1 8 1``
     - no_resolved_plateau
     - ``nonpos_G=91``，``rsd=29``

64 条独立短轨迹已经消除了 ``nonpos_G``，但没有把平台 RSD 降到生产门槛
3% 以下。因此当前失败不能简单归因于“G 出现负值”；固定原点相关本身的
长时间噪声仍足以破坏平台判定。

固定原点与滑动参考的差异
------------------------

对 40 个 10 ps 块做固定原点平均，再用中点法计算 ``G``；参考则使用
seeds ``305–306`` 的滑动原点相关。两者对比如下。

.. list-table:: 固定原点平均与独立长时参考
   :header-rows: 1

   * - 时间 (ps)
     - 固定原点 G
     - 滑动参考 G
   * - 0.08
     - 3.65
     - 4.95
   * - 0.18
     - 3.93
     - 3.51
   * - 0.28
     - 3.20
     - 3.79
   * - 0.47
     - 3.34
     - 3.55
   * - 1.02
     - 4.76
     - 3.05
   * - 1.98
     - 4.73
     - 3.49
   * - 2.98
     - 1.22
     - 3.50
   * - 3.98
     - -1.54
     - 3.48
   * - 4.98
     - -2.31
     - 3.48

固定原点平均的 ``C/C0`` 在 2–5 ps 仍为 ``0.017 → 0.167 → 0.128 → 0.141``，
而真实长时相关已接近零；这使记忆核反演对长时间噪声非常敏感。滑动参考通过
大量时间原点平均把同一体系的慢尾噪声压下去，因而出现稳定平台。当前结果
支持“固定原点采样预算不足/未收敛”，暂不支持“LJ 体系没有可用参考平台”。

已排除的解释
------------

* **不是没有非谐性。** 120 K 的 LJ Ar 已是液体/强非谐体系，且长时滑动
  参考本身给出可辨平台。
* **不是势函数或温度失控。** NVT 温度保持在约 113–128 K；NVE 能量和温度
  未见异常漂移。
* **不是单位换算造成的伪平台。** 已用 ``compute jp jk`` 与固定原点电流的
  内部单位关系核对；转换成 eV·Å/ps 后再输入分析器。
* **不是简单增加轨迹条数就能解决。** 64 条独立短轨迹把 ``nonpos_G`` 消掉，
  但 RSD 仍为 100%，说明系统的固定原点尾部方差很大。

PIMD 构型采样诊断
-----------------

``tools/qct/diagnose_pimd_sampling.py`` 对已有 27 K Neon LJ pilot 的
8/16 珠轨迹做了结构采样诊断。两条轨迹均为 30 帧、间隔 0.2 ps：

.. list-table:: 环聚合物结构诊断
   :header-rows: 1

   * - 珠数
     - 环半径平方 (Å\ :sup:`2`)
     - ``tau`` (ps)
     - ``N_eff``
     - 建议 2τ 步长
   * - 8
     - 0.020749 ± 0.000153
     - 0.100
     - 30.0
     - 1
   * - 16
     - 0.021027 ± 0.000200
     - 0.140
     - 21.4
     - 2

8→16 珠的环半径平方增加 1.34%，两套数据在合并标准误的两倍以内；珠 0 到
质心的距离增加 0.85%，也在误差内。该结果只说明结构展宽对珠数不敏感，
不等于热导率收敛。现有 ``thermo.out`` 只有 6 个 1 ps 间隔的势能样本，
有效样本数低于 20，工具会给出明确警告；后续生产必须加密
``dump_thermo``，并用 ``--min-spacing-ps`` 让驱动的原点选择与诊断结果一致。

独立 RPMD 量子液体对照
-----------------------

为避免只用经典 LJ 数据自证，另对同一 27 K、108 原子 Neon LJ 体系跑了
16 条独立 8 珠 RPMD 轨迹（seeds ``81201–81216``）。每条先做 10 ps PIMD
平衡，再做 30 ps RPMD 生产；每 20 步写出全部 bead，电流采样间隔
0.04 ps。固定原点 LSC 使用 16 珠构型的 30 个 bead 快照，最长相关时间
2.5 ps；另用同一传播参数补跑 8 珠的 30 个快照作珠数对照。

``analyze_lj_lsc_ivr.py`` 使用 bead 平均的线性电流与传播总电流做滑动
Green–Kubo 积分。该电流没有加入 RPMD 弹簧势能电流项，因此这里只把它
当作独立的近似量子对照，而不是严格的 RPMD Kubo 热导率。运行分析：:

    python3 tools/qct/analyze_lj_lsc_ivr.py \
      /home/cuser/GPUMD_runs/lsc-neon-ywuk5m08 --max-lag-ps 29.96

.. list-table:: Neon 27 K 独立方法对照（W/(m·K)，误差为跨轨迹标准误）
   :header-rows: 1

   * - 时间 (ps)
     - 固定原点 LSC (16 珠)
     - 经典 NVE
     - RPMD linear→total
     - RPMD total→total
   * - 2
     - 0.1045 ± 0.0449 (30)
     - 0.0840 ± 0.0090 (4)
     - 0.1079 ± 0.0082 (16)
     - 0.1494 ± 0.0118 (16)
   * - 5
     - —
     - 0.0846 ± 0.0128
     - 0.0972 ± 0.0147
     - 0.1261 ± 0.0199
   * - 10
     - —
     - 0.0821 ± 0.0139
     - 0.0399 ± 0.0121
     - 0.0527 ± 0.0149
   * - 25
     - —
     - 0.0334 ± 0.0256
     - -0.0865 ± 0.0200
     - -0.1151 ± 0.0302

2 ps 处 RPMD linear→total 与固定原点 LSC 一致，5 ps 处与经典值相差
不到一个合并标准误；但 RPMD 曲线在 10 ps 后持续下降，25 ps 已为负值，说明
当前独立量子对照尚未形成长时平台。它足以排除“LSC 值量级完全错误”，
但不足以给出收敛的量子热导率。下一步必须补充 16/32 珠收敛、RPMD 弹簧
电流项、更大盒子和更多独立轨迹；不能把 25 ps 的负积分当作物理结果。

8 珠固定原点 LSC 在 2、3 ps 的积分分别为
``0.1540 ± 0.0472``、``0.0990 ± 0.0496``；16 珠对应
``0.1045 ± 0.0449``、``0.0868 ± 0.0620``。两套结果在误差内一致，
30 个原点下也都未解析出 MZ 平台，因此当前数据只能说明没有可见的强珠数
偏差，不能宣称热导率已对珠数收敛。

当前问题
--------

1. **固定原点统计量收敛慢。** 10 ps 短轨迹在 2–5 ps 已由少数大波动主导；
   64 条仍不足。约 3000 个原点才在当前 LJ 工作点解析出平台，计算量主要
   花在独立母轨迹上，而不是单条轨迹长度。
2. **重叠窗口不是独立样本。** 每 2 ps 取一个 5 ps 窗口会产生相关样本；
   bootstrap 必须按母轨迹重采样，不能按窗口独立重采样。
3. **参考与待测估计量不同。** 长时参考使用滑动原点，MZ 使用固定原点。
   两者在平稳系综上应给同一 GK 极限，但有限轨迹下固定原点方差明显更大；
   不能把滑动参考直接当成 MZ 的输入端。
4. **有限尺寸效应仍存在。** 256 原子小盒的 15 ps 以后参考积分开始下降；
   当前平台只能作为短时方法验证，不是材料级热导率预测。
5. **本基准是经典 NVE。** 它验证 MZ 反演和固定原点统计，不等价于验证
   Wigner 初态、量子 Kubo 插入或 LSC-IVR 的量子修正。

新版复算协议
------------

``tools/Analysis_and_Processing/lsc_lj_benchmark.py`` 用 30 条各 200 ps 的
NVE 母轨迹，每隔 2 ps 截取有效长度 5 ps 的固定原点样本，得到 2940 个原点。
滑动参考来自另 6 条各 200 ps 的轨迹。电流采样间隔 0.02 ps，采用默认无平滑
的 ``--plateau 0.3 2.5 0.4``，沿用 RSD 等所有筛选门槛。扫描前 4、8、16、30
条母轨迹的累计结果，以 5 ps 的滑动 GK 值检验 5% 相对误差目标。重叠窗口可能
相关，bootstrap 以整条母轨迹为抽样单位。2940 是窗口数量，独立母轨迹有 30 条。

新版复算结果
------------

使用 WSL 上的 RTX A2000 Laptop 和现有 GPUMD 5.9.1 ``src/gpumd``，其 SHA-256 为
``a05da8572839bba7ddf313ccacdeb5ef32f2851d935e87d7f64f6c1af806f4e9``。
固定原点母轨迹种子为 ``401–430``，独立滑动参考种子为 ``501–506``。
完整输入、日志、``settings.json``、``summary.json``、``reference.csv`` 和
``fixed_products.npz`` 保存在 ``/home/cuser/GPUMD_runs/lsc-lj-Pb03iy/run/``。

.. list-table:: 固定原点的累计收敛检查
   :header-rows: 1

   * - 母轨迹数
     - 固定原点数
     - 通过窗口数
     - 平台 RSD
     - MZ (W/(m·K))
   * - 4
     - 392
     - 1/90
     - 2.88%
     - 0.20498
   * - 8
     - 784
     - 1/90
     - 2.95%
     - 0.20989
   * - 16
     - 1568
     - 28/90
     - 2.46%
     - 0.20446
   * - 30
     - 2940
     - 61/90
     - 1.81%
     - 0.21334

最终平台为 1.53–1.93 ps，``G = 3.34756 ps^-1``，前向重构 RMSE 为 0.00342。
按母轨迹重抽样，300 次中有 280 次得到平台，95% 百分位区间为
``[0.18720, 0.23548] W/(m·K)``。少量母轨迹时通过的窗口随样本集合变化，
单次通过的窗口不能用于确定一般性的最小原点数。

独立参考的 2、3、5、8、10 ps 积分分别为 ``0.19704、0.20316、0.20558、0.19613、
0.20978 W/(m·K)``。各母轨迹的 5 ps 结果范围为 ``0.16168–0.26072 W/(m·K)``。
同一参考曲线在 5 ps 的归一化积分为 ``0.30145 ps``，倒数为 ``3.31730 ps^-1``，
最后一个中点 4.99 ps 的 ``G = 3.27744 ps^-1``。新表的两种量均由同一相关曲线
算出。3.77% 是在指定比较滞后上的点估计差异，母轨迹离散度和 bootstrap 区间
仍限制了统计精度。两套运行均按名义采样温度 120 K 归一化。

另按旧参考设置重跑 ``305–306``，电流步距 0.05 ps，各 100 ps，5 ps 滑动积分为
``0.17452 W/(m·K)``，零时 SI 点积为 ``3.47104e-33``。这是新数据的结果，
旧表的 ``0.2418`` 只记录归一化修正。旧原始轨迹目录已经清理，无法复现其
轨迹文件或裁决旧 G 表的预处理差异。重跑数据位于
``/home/cuser/GPUMD_runs/lsc-lj-legacy-62iwvg/run/``。

复现命令
--------

新版使用 ASE 自动生成模型并隔离每条轨迹的输入和输出::

    python3 tools/Analysis_and_Processing/lsc_lj_benchmark.py \
      --gpumd src/gpumd --work /path/to/new-lj-benchmark-dir

复现历史短轨迹时，可用 ASE 手动生成模型::

    from ase.build import bulk
    from ase.io import write
    import numpy as np

    atoms = bulk('Ar', 'fcc', a=5.4, cubic=True).repeat((4, 4, 4))
    atoms.set_array('group', np.zeros(len(atoms), dtype=int))
    write('model.xyz', atoms, format='extxyz')

在隔离的短轨迹目录中准备 ``run.in`` 后运行::

    cp /path/to/gpumd/potentials/lj/Ar_10A.txt lj.txt
    /path/to/gpumd/src/gpumd

把 ``compute.out`` 转为分析器输入::

    python3 - <<'PY'
    from pathlib import Path
    import numpy as np

    unit_ps = 10.18051e-3
    data = np.atleast_2d(np.loadtxt('compute.out'))
    current = (data[:, :3] + data[:, 3:]) / unit_ps
    times = np.arange(1, len(current) + 1) * 0.05
    times -= times[0]
    with open('current.csv', 'w') as stream:
        stream.write('# seed=211 temperature_K=120 '
                     'volume_A3=10077.696 log_weight=0\n')
        stream.write('time_ps,Jx_eVA_ps,Jy_eVA_ps,Jz_eVA_ps\n')
        for time, row in zip(times, current):
            stream.write(f'{time:.17g},{row[0]:.17g},'
                         f'{row[1]:.17g},{row[2]:.17g}\n')
    PY

运行固定原点 MZ 扫描::

    python3 tools/Analysis_and_Processing/lsc_thermal.py \
      /tmp/lsc-lj-bench120.t3eq0e_v/short/*.csv \
      --wigner-proxy --plateau .5 5 .5 --windows 1 3 5 \
      --output /tmp/lsc-lj-bench120.t3eq0e_v/short64_mz_0

验证状态
--------

* LJ 120 K 短轨迹和长轨迹均已成功运行，温度和能量稳定。
* 历史长轨迹的 5 ps 滑动积分经迹归一化修正为 ``0.2418 W/(m·K)``。
* 固定原点 MZ 在 12、64 条短轨迹和 40 个长轨迹块上均未解析出平台。
* 64 条短轨迹的失败点已从 ``nonpos_G`` 转为平台 RSD，说明样本量和尾部
  统计仍是主要瓶颈。
* 新版 2940 原点运行通过 5% 点估计比较，母轨迹级置信区间已记录。
* CPU 回归覆盖中点 MZ、电流单位、单次迹平均、Kubo 配对方差、线性插入、
  谐振动能三次项参照、RPMD 运行积分汇总，以及周期 LJ Hessian。GPUMD 集成回归覆盖
  ``dump_lsc_current`` 与 PIMD 到局部 NVE 的 NEP/LJ 闭环；NEP 闭环还
  检查 ``--kubo-mode kinetic-cubic`` 的 ``kubo.csv`` 等于线性与三次动能
  插入之和。
* ``kinetic-cubic`` 的动能项由每个原点的瞬时梯度与 Hessian 构造局域谐波
  Kubo 插入，非负曲率是硬条件。势能对流和维里的完整 Kubo 变换仍未实现，
  独立量子液体长时对照也仍待完成。

相关文件
--------

* ``tools/Analysis_and_Processing/lsc_thermal.py``
* ``tools/Analysis_and_Processing/lsc_lj_benchmark.py``
* ``tools/qct/analyze_lj_lsc_ivr.py``
* ``tests_pytest/test_lsc_lha_lga.py``
* ``tests_pytest/test_lsc_thermal.py``
* ``doc/gpumd/input_parameters/ensemble_lsc_ivr.rst``
* ``docs/lsc_ivr_thermal_diagnostics.md``
