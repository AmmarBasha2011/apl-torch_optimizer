"""مولّد تلقائياً — مكتبة torch_optimizer لـ APL.

مكتبة torch_optimizer للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية torch_optimizer، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TORCH_OPTIMIZER_FUNCS = {
    "تورتش_وبتيميزير_ا_2_جراد_A_2_جراد_وني": "torch_optimizer.a2grad.A2GradUni",
    "تورتش_وبتيميزير_ا_2_جراد_A_2_جراد_وني_ستيب": "torch_optimizer.a2grad.A2GradUni.step",
    "تورتش_وبتيميزير_ا_2_جراد_A_2_جراد_يكسب": "torch_optimizer.a2grad.A2GradExp",
    "تورتش_وبتيميزير_ا_2_جراد_A_2_جراد_يكسب_ستيب": "torch_optimizer.a2grad.A2GradExp.step",
    "تورتش_وبتيميزير_ا_2_جراد_A_2_جراد_ينك": "torch_optimizer.a2grad.A2GradInc",
    "تورتش_وبتيميزير_ا_2_جراد_A_2_جراد_ينك_ستيب": "torch_optimizer.a2grad.A2GradInc.step",
    "تورتش_وبتيميزير_ابولو_ابولو": "torch_optimizer.apollo.Apollo",
    "تورتش_وبتيميزير_ابولو_ابولو_ستيب": "torch_optimizer.apollo.Apollo.step",
    "تورتش_وبتيميزير_اجمو_اج_مو": "torch_optimizer.aggmo.AggMo",
    "تورتش_وبتيميزير_اجمو_اج_مو_ستيب": "torch_optimizer.aggmo.AggMo.step",
    "تورتش_وبتيميزير_اجمو_اج_مو_فروم_يكسب_فورم": "torch_optimizer.aggmo.AggMo.from_exp_form",
    "تورتش_وبتيميزير_اداباوند_ادا_باوند": "torch_optimizer.adabound.AdaBound",
    "تورتش_وبتيميزير_اداباوند_ادا_باوند_ستيب": "torch_optimizer.adabound.AdaBound.step",
    "تورتش_وبتيميزير_ادابيليف_ادا_بيليف": "torch_optimizer.adabelief.AdaBelief",
    "تورتش_وبتيميزير_ادابيليف_ادا_بيليف_ستيب": "torch_optimizer.adabelief.AdaBelief.step",
    "تورتش_وبتيميزير_ادافاكتور_ادافاكتور": "torch_optimizer.adafactor.Adafactor",
    "تورتش_وبتيميزير_ادافاكتور_ادافاكتور_ستيب": "torch_optimizer.adafactor.Adafactor.step",
    "تورتش_وبتيميزير_ادامب_ادام_P": "torch_optimizer.adamp.AdamP",
    "تورتش_وبتيميزير_ادامب_ادام_P_ستيب": "torch_optimizer.adamp.AdamP.step",
    "تورتش_وبتيميزير_ادامود_ادا_مود": "torch_optimizer.adamod.AdaMod",
    "تورتش_وبتيميزير_ادامود_ادا_مود_ستيب": "torch_optimizer.adamod.AdaMod.step",
    "تورتش_وبتيميزير_اداهيسيان_اداهيسيان": "torch_optimizer.adahessian.Adahessian",
    "تورتش_وبتيميزير_اداهيسيان_اداهيسيان_جلب_تراك": "torch_optimizer.adahessian.Adahessian.get_trace",
    "تورتش_وبتيميزير_اداهيسيان_اداهيسيان_ستيب": "torch_optimizer.adahessian.Adahessian.step",
    "تورتش_وبتيميزير_اكسجد_اك_SGD": "torch_optimizer.accsgd.AccSGD",
    "تورتش_وبتيميزير_اكسجد_اك_SGD_ستيب": "torch_optimizer.accsgd.AccSGD.step",
    "تورتش_وبتيميزير_بيد_PID": "torch_optimizer.pid.PID",
    "تورتش_وبتيميزير_بيد_PID_ستيب": "torch_optimizer.pid.PID.step",
    "تورتش_وبتيميزير_جلب": "torch_optimizer.get",
    "تورتش_وبتيميزير_ديفجراد_ديف_جراد": "torch_optimizer.diffgrad.DiffGrad",
    "تورتش_وبتيميزير_ديفجراد_ديف_جراد_ستيب": "torch_optimizer.diffgrad.DiffGrad.step",
    "تورتش_وبتيميزير_رادام_R_ادام": "torch_optimizer.radam.RAdam",
    "تورتش_وبتيميزير_رادام_R_ادام_ستيب": "torch_optimizer.radam.RAdam.step",
    "تورتش_وبتيميزير_سجدب_SGDP": "torch_optimizer.sgdp.SGDP",
    "تورتش_وبتيميزير_سجدب_SGDP_ستيب": "torch_optimizer.sgdp.SGDP.step",
    "تورتش_وبتيميزير_سجدو_SGDW": "torch_optimizer.sgdw.SGDW",
    "تورتش_وبتيميزير_سجدو_SGDW_ستيب": "torch_optimizer.sgdw.SGDW.step",
    "تورتش_وبتيميزير_سواتس_SWATS": "torch_optimizer.swats.SWATS",
    "تورتش_وبتيميزير_سواتس_SWATS_ستيب": "torch_optimizer.swats.SWATS.step",
    "تورتش_وبتيميزير_شامبو_شامبو": "torch_optimizer.shampoo.Shampoo",
    "تورتش_وبتيميزير_شامبو_شامبو_ستيب": "torch_optimizer.shampoo.Shampoo.step",
    "تورتش_وبتيميزير_قهادام_QH_ادام": "torch_optimizer.qhadam.QHAdam",
    "تورتش_وبتيميزير_قهادام_QH_ادام_ستيب": "torch_optimizer.qhadam.QHAdam.step",
    "تورتش_وبتيميزير_قهم_QHM": "torch_optimizer.qhm.QHM",
    "تورتش_وبتيميزير_قهم_QHM_ستيب": "torch_optimizer.qhm.QHM.step",
    "تورتش_وبتيميزير_لارس_LARS": "torch_optimizer.lars.LARS",
    "تورتش_وبتيميزير_لارس_LARS_ستيب": "torch_optimizer.lars.LARS.step",
    "تورتش_وبتيميزير_لامب_لامب": "torch_optimizer.lamb.Lamb",
    "تورتش_وبتيميزير_لامب_لامب_ستيب": "torch_optimizer.lamb.Lamb.step",
    "تورتش_وبتيميزير_لوكاهيد_لوكاهيد": "torch_optimizer.lookahead.Lookahead",
    "تورتش_وبتيميزير_لوكاهيد_لوكاهيد_حالة_قاموس": "torch_optimizer.lookahead.Lookahead.state_dict",
    "تورتش_وبتيميزير_لوكاهيد_لوكاهيد_حمّل_حالة_قاموس": "torch_optimizer.lookahead.Lookahead.load_state_dict",
    "تورتش_وبتيميزير_لوكاهيد_لوكاهيد_زيرو_جراد": "torch_optimizer.lookahead.Lookahead.zero_grad",
    "تورتش_وبتيميزير_لوكاهيد_لوكاهيد_ستيب": "torch_optimizer.lookahead.Lookahead.step",
    "تورتش_وبتيميزير_مادجراد_مادجراد": "torch_optimizer.madgrad.MADGRAD",
    "تورتش_وبتيميزير_مادجراد_مادجراد_ستيب": "torch_optimizer.madgrad.MADGRAD.step",
    "تورتش_وبتيميزير_نوفوجراد_نوفو_جراد": "torch_optimizer.novograd.NovoGrad",
    "تورتش_وبتيميزير_نوفوجراد_نوفو_جراد_ستيب": "torch_optimizer.novograd.NovoGrad.step",
    "تورتش_وبتيميزير_يوجي_يوجي": "torch_optimizer.yogi.Yogi",
    "تورتش_وبتيميزير_يوجي_يوجي_ستيب": "torch_optimizer.yogi.Yogi.step",
}

TORCH_OPTIMIZER_CONSTS = {
    "تورتش_وبتيميزير_قهم_QHM_GRAD": "torch_optimizer.qhm.QHM.GRAD",
    "تورتش_وبتيميزير_قهم_QHM_ديريكت": "torch_optimizer.qhm.QHM.DIRECT",
}

IMPORT_MODULES = ['torch_optimizer', 'torch_optimizer.a2grad', 'torch_optimizer.accsgd', 'torch_optimizer.adabelief', 'torch_optimizer.adabound', 'torch_optimizer.adafactor', 'torch_optimizer.adahessian', 'torch_optimizer.adamod', 'torch_optimizer.adamp', 'torch_optimizer.aggmo', 'torch_optimizer.apollo', 'torch_optimizer.diffgrad', 'torch_optimizer.lamb', 'torch_optimizer.lars', 'torch_optimizer.lookahead', 'torch_optimizer.madgrad', 'torch_optimizer.novograd', 'torch_optimizer.pid', 'torch_optimizer.qhadam', 'torch_optimizer.qhm', 'torch_optimizer.radam', 'torch_optimizer.sgdp', 'torch_optimizer.sgdw', 'torch_optimizer.shampoo', 'torch_optimizer.swats', 'torch_optimizer.yogi']
IMPORT_CHECK = r"(?<![\w.])(?:torch_optimizer)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TORCH_OPTIMIZER_HELP = [
    "# torch_optimizer - مكتبة torch_optimizer للغة APL",
]

_TORCH_OPTIMIZER_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _torch_optimizer_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TORCH_OPTIMIZER_CONSTS:
        return TORCH_OPTIMIZER_CONSTS[word]
    if word in TORCH_OPTIMIZER_FUNCS:
        return TORCH_OPTIMIZER_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TORCH_OPTIMIZER_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TORCH_OPTIMIZER_TOKEN.sub(_torch_optimizer_replace, text)
