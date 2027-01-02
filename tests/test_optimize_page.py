"""The page: every task opens and solves, with and without a file, and keeps what was typed."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import optimize_store as store
from test_app import clean, open_app

SOLVER, SIM = "🧮 Solver", "🎲 Simulation"
LP, FIN, PRO, POR = "📐 Linear programming", "💰 Financial", "🛠️ Project", "📊 Portfolio"
TASKS = [(FIN, "op_f_what", "Share a budget", "f_share"), (FIN, "op_f_what", "Cover a need at the lowest cost", "f_cover"), (FIN, "op_f_what", "Use scarce resources for the best margin", "f_margin"), (PRO, "op_p_what", "Staff each period", "p_staff"), (PRO, "op_p_what", "Finish earlier", "p_time"), (PRO, "op_p_what", "Assign jobs", "p_jobs"), (POR, "op_i_what", "Choose projects", "i_pick")]


def page(tab, monkeypatch, home, dataset=None):
    if dataset:
        monkeypatch.setenv("EDA_ML_HOME", str(home))
        at = AppTest.from_file("../app.py", default_timeout=120)
        at.session_state["select_dataset_sidebar"] = dataset
        at.session_state["page"] = "Optimization"
        at.session_state["op_tabs"] = tab
        return at.run()

    def alone():
        import streamlit as st
        from src.ui import optimize_page
        optimize_page.render(st.session_state.get("frame"), "x")
    monkeypatch.setenv("EDA_ML_HOME", str(home))
    at = AppTest.from_function(alone, default_timeout=120)
    at.session_state["op_tabs"] = tab
    return at


def test_more_cost_is_red_and_more_margin_is_green():
    from src import optimize as op, viz_style as ft
    from src.ui import optimize_page
    for goal, color in ((op.MIN, ft.NEGATIVE), (op.MAX, ft.POSITIVE)):
        fig = optimize_page._changes(pd.Series({"a": 5.0}), op.Problem(goal, (op.Decision("x", 1),), ()))
        assert list(fig.data[0].marker.color) == [color]


def text(at):
    return " ".join(m.value for m in [*at.markdown, *at.subheader, *at.info, *at.warning, *at.caption])


def test_every_lesson(monkeypatch, tmp_path):
    at = clean(page(LP, monkeypatch, tmp_path).run())
    for o in at.selectbox(key="op_l_lesson").options:
        clean(at.selectbox(key="op_l_lesson").select(o).run())
        assert at.code


@pytest.mark.parametrize("tab,radio,task,key", TASKS, ids=[t[3] for t in TASKS])
def test_every_task_is_solved_saved_and_opened(monkeypatch, tmp_path, tab, radio, task, key):
    at = clean(page(tab, monkeypatch, tmp_path).run())
    at = clean(at.radio(key=radio).set_value(task).run())
    assert "The best plan" in text(at) and not at.info and len(at.metric) >= 3
    before = at.metric[0].value
    clean(at.button(key=f"btn_opt_save_{key}").click().run())
    assert store.names(task) == [task]
    numbers = [n for n in at.number_input if n.key.startswith(f"op_{key}")]
    if numbers:
        at = clean(numbers[0].set_value(numbers[0].value * 1.5 + 1).run())
    clean(at.button(key=f"btn_opt_open_{key}").click().run())
    assert at.metric[0].value == before and not at.exception
    clean(at.button(key=f"btn_opt_delete_{key}").click().run())
    assert store.names(task) == []


def test_own_model_and_the_extra_parts(monkeypatch, tmp_path):
    at = clean(page(LP, monkeypatch, tmp_path).run())
    at = clean(at.radio(key="op_l_what").set_value("Make my own model").run())
    assert at.metric[0].value == "3,600"
    at = clean(at.toggle(key="op_l_own_ranges").set_value(True).run())
    at = clean(at.toggle(key="op_l_own_steps").set_value(True).run())
    at = clean(at.slider(key="op_l_own_reach").set_value(100).run())
    assert any("The plan stays the same" in c.proto.spec for c in at.get("plotly_chart"))
    assert "One number is moved at a time" in text(at)
    at = clean(at.radio(key="op_l_own_goal").set_value("Lowest").run())
    assert at.metric[0].value == "0"


def test_numbers_are_kept_when_another_task_or_tab_is_opened(monkeypatch, tmp_path):
    at = clean(page(PRO, monkeypatch, tmp_path).run())
    at = clean(at.number_input(key="op_p_staff_start").set_value(3.0).run())
    at = clean(at.radio(key="op_p_what").set_value("Finish earlier").run())
    at = clean(at.radio(key="op_p_what").set_value("Staff each period").run())
    assert at.number_input(key="op_p_staff_start").value == 3.0


def frame(seed=1):
    r = np.random.default_rng(seed)
    n = 90
    d = pd.DataFrame({"zz1": pd.date_range("2018-01-31", periods=n, freq="ME")})
    for i in range(4):
        d[f"zz{i + 2}"] = 50 * (i + 1) * (1 + r.normal(0.004 * (i + 1), 0.01 * (i + 1), n)).cumprod()
    return d


@pytest.mark.parametrize("long", [False, True])
def test_a_portfolio_from_prices_in_columns_or_rows(monkeypatch, tmp_path, long):
    d = frame()
    if long:
        d = d.melt("zz1", var_name="w1", value_name="w2").sample(frac=1, random_state=0)
    at = page(POR, monkeypatch, tmp_path)
    at.session_state["frame"] = d
    at.session_state["op_i_what"] = "Return against risk"
    at = clean(at.run())
    assert at.radio[1].value == "Prices" and len(at.metric) == 3 and any("periods" in w.value for w in at.warning)
    safe = clean(at.slider(key="op_i_target").set_value(0).run()).metric[0].value
    high = clean(at.slider(key="op_i_target").set_value(100).run()).metric[0].value
    assert float(high[:-1]) > float(safe[:-1])


def test_a_file_without_prices_gives_a_message(monkeypatch, tmp_path):
    at = page(POR, monkeypatch, tmp_path)
    at.session_state["op_i_what"] = "Return against risk"
    assert "needs a file" in text(clean(at.run()))
    at.session_state["frame"] = pd.DataFrame({"a": ["x", "y"] * 20, "b": np.arange(40) % 7})
    assert "at least two columns" in text(clean(at.run()))


@pytest.mark.parametrize("task,key", [("Share a budget", "f_share"), ("Use scarce resources for the best margin", "f_margin")])
@pytest.mark.parametrize("renamed", [False, True])
def test_filling_in_from_a_file(monkeypatch, tmp_path, task, key, renamed):
    r = np.random.default_rng(5)
    d = pd.DataFrame({"department": np.repeat(["Care", "School", "Roads"], 30), "cost": r.uniform(50, 90, 90), "cases": r.uniform(2, 9, 90)})
    at = page(FIN, monkeypatch, tmp_path)
    at.session_state["frame"] = d.set_axis(["q", "w", "e"], axis=1) if renamed else d
    at.session_state["op_f_what"] = task
    at = clean(at.run())
    at = clean(at.button(key=f"btn_opt_fill_{key}").click().run())
    got = at.session_state[f"opt_now_{key}" if key == "f_share" else f"opt_now_{key}_o"]
    assert sorted(got.iloc[:, 0]) == ["Care", "Roads", "School"]
    if key == "f_share":
        assert at.number_input(key="op_f_share_total").value == pytest.approx(d.cost.sum())
    else:
        assert "lacks a number under Amount" in text(at)          # the file cannot know how much there is


@pytest.mark.parametrize("dataset", ["financial_test_data.csv", "simulated_erp_oppvekst_2026.csv"])
def test_all_tabs_in_the_app(monkeypatch, tmp_path, dataset):
    for tab in (SOLVER, LP, FIN, PRO, POR, SIM):
        clean(page(tab, monkeypatch, tmp_path, dataset))


def test_uncertain_costs_extra_limits_and_the_log(monkeypatch, tmp_path):
    from src import decide_store
    at = clean(page(POR, monkeypatch, tmp_path).run())
    share = lambda: {m.label: m.value for m in at.metric}["Chance that the best plan costs too much"]
    before = float(share().strip("%"))
    at = clean(at.number_input(key="op_i_pick_high").set_value(200.0).run())
    assert float(share().strip("%")) >= before
    at.session_state["opt_now_i_pick_more"] = pd.DataFrame({"Limit": ["Leaders"], "Amount": [1.0]})
    at.session_state["opt_round_i_pick_more"] += 1                   # as if it had been typed
    at.session_state["opt_base_i_pick_more"] = at.session_state["opt_now_i_pick_more"]
    at = clean(at.run())
    assert "Leaders" in at.session_state["opt_now_i_pick"] and (at.session_state["opt_now_i_pick"].Leaders == 0).all()
    at = clean(at.radio(key="op_i_pick_choice").set_value(decide_store.REJECTED).run())
    at = at.button(key="btn_opt_log_i_pick").click().run()
    assert "Write why" in at.error[0].value and decide_store.log().empty
    at = clean(at.text_input(key="op_i_pick_why").set_value("Too early").run())
    at = clean(at.button(key="btn_opt_log_i_pick").click().run())
    assert decide_store.log().iloc[0].reason == "Too early"


def test_a_model_saved_before_the_new_columns_still_opens(monkeypatch, tmp_path):
    at = clean(page(POR, monkeypatch, tmp_path).run())
    old = at.session_state["opt_now_i_pick"].drop(columns=["Cost low (%)", "Cost high (%)"])
    at.session_state["opt_base_i_pick"] = old
    at.session_state["opt_now_i_pick"] = old
    at.session_state["opt_round_i_pick"] += 1
    at = clean(at.run())
    assert "The best plan" in text(at) and not at.info


def test_curves_and_how_it_works(monkeypatch, tmp_path):
    at = page(LP, monkeypatch, tmp_path)
    at.session_state["frame"] = pd.DataFrame({"qz": np.arange(40) % 8 * 10 + 50.0, "vv": 900 - 4.0 * (np.arange(40) % 8 * 10 + 50) + np.random.default_rng(0).normal(0, 9, 40)})
    at = clean(at.run())
    at = clean(at.radio(key="op_l_what").set_value("Curves and prices").run())
    at = clean(at.number_input(key="op_l_c_most").set_value(10.0).run())
    assert "One more unit of room is worth" in text(at)
    at = clean(at.radio(key="op_l_curve").set_value("The best price when demand falls").run())
    assert at.metric[0].label == "Best price"
    at = clean(at.toggle(key="op_l_p_file").set_value(True).run())
    at = clean(at.selectbox(key="op_l_p_price").select("qz").run())
    assert abs(float(at.metric[0].value) - (900 / 4 + 20) / 2) < 4
    at = clean(at.radio(key="op_l_what").set_value("How solvers work").run())
    assert "branch and bound" in text(at)


# ---- Lessons with input fields
def metrics(at):
    return {m.label: m.value for m in at.metric}


def test_the_first_lesson_follows_what_is_typed(monkeypatch, tmp_path):
    at = clean(page(LP, monkeypatch, tmp_path).run())
    assert "The highest margin is 3,600." in text(at)
    at = clean(at.text_input(key="op_l_m_n0").set_value("Boats").run())
    at = clean(at.number_input(key="op_l_m_w0").set_value(900.0).run())
    at = clean(at.number_input(key="op_l_m_a0").set_value(5.0).run())
    assert "The highest margin is 5,250." in text(at) and "Boats 5" in text(at) and "Boats" in at.latex[0].value
    at = clean(at.number_input(key="op_l_m_rows").set_value(4).run())
    at = clean(at.text_input(key="op_l_m_n1").set_value("Boats").run())
    assert "their own name" in text(at)
    at = clean(at.button(key="btn_opt_learn_again").click().run())
    assert "The highest margin is 3,600." in text(at)
    at = clean(at.number_input(key="op_l_try_typed_0").set_value(9.0).run())
    assert "Not possible" in text(at) and "Saw hours" in text(at)


@pytest.mark.parametrize("start", ["Lowest cost: two kinds of advertising", "Several plans are equally good", "A limit that never matters", "A limit is missing", "No plan is possible"])
def test_the_special_cases_work_in_the_four_first_lessons(monkeypatch, tmp_path, start):
    at = clean(page(LP, monkeypatch, tmp_path).run())
    at = clean(at.selectbox(key="op_l_m_start").select(start).run())
    for o in at.selectbox(key="op_l_lesson").options[:4]:
        at = clean(at.selectbox(key="op_l_lesson").select(o).run())
        assert at.code


def test_the_shadow_price_is_tested_until_it_breaks(monkeypatch, tmp_path):
    at = clean(page(LP, monkeypatch, tmp_path).run())
    at = clean(at.selectbox(key="op_l_lesson").select(at.selectbox(key="op_l_lesson").options[2]).run())
    at = clean(at.selectbox(key="op_l_more_limit").select("Paint hours").run())
    slide = lambda: next(s for s in at.slider if s.key.startswith("op_l_more_Paint"))
    at = clean(slide().set_value(6.0).run())
    assert metrics(at)["What happens"] == "+600" and "still holds" in text(at)
    at = clean(slide().set_value(12.0).run())
    assert metrics(at)["The shadow price says"] == "+1,200" and metrics(at)["What happens"] == "+600" and "Too far" in text(at)


# ---- Solver
@pytest.mark.parametrize("case", range(10))
def test_every_start_gives_every_report(monkeypatch, tmp_path, case):
    at = clean(page(SOLVER, monkeypatch, tmp_path).run())
    at = clean(at.selectbox(key="op_v_case").select_index(case).run())
    assert "Results" in text(at) and not at.info and not at.warning
    for report in at.segmented_control(key="op_v_report").options:
        at = clean(at.segmented_control(key="op_v_report").set_value(report).run())
        shown = [w for k in ("metric", "slider", "selectbox", "number_input", "radio", "text_input", "toggle") for w in at.get(k)]
        assert all(w.proto.help for w in shown)


def test_the_solver_is_pulled_made_safe_and_saved(monkeypatch, tmp_path):
    at = clean(page(SOLVER, monkeypatch, tmp_path).run())
    total = at.metric[0].value
    report = lambda name: clean(at.segmented_control(key="op_v_report").set_value(name).run())
    at = report("What-if")
    pull = next(s for s in at.slider if "_pull_l_" in s.key)
    at = clean(pull.set_value(-50).run())
    assert at.metric[4].value != total and "The plan is different" in text(at)
    at = report("Simulation")
    got = metrics(at)
    at = clean(at.slider(key="op_v_sure").set_value(99).run())
    first, safe = ((float(m[k].strip("%"))) for m, k in ((metrics(at), "Chance that the best plan breaks a limit"), (metrics(at), "The same for the safe plan")))
    assert first > 20 and safe <= 2 and len(got) == len(metrics(at))
    at = report("Save and export")
    at = clean(at.button(key="btn_opt_save_v_0").click().run())
    assert store.names("Solver: Production planning") == ["Solver: Production planning"]
    at = clean(at.radio(key="op_v_0_goal").set_value("Lowest").run())
    at = clean(at.button(key="btn_opt_open_v_0").click().run())
    assert at.metric[0].value == total


# ---- Simulation
def test_the_working_day(monkeypatch, tmp_path):
    at = clean(page(SIM, monkeypatch, tmp_path).run())
    got = metrics(at)
    assert got["Average profit per day"] != got["With only averages"]
    at = clean(at.number_input(key="op_s_fixed").set_value(9000.0).run())
    assert float(at.metric[1].value.strip("%")) > float(got["Chance of a loss"].strip("%"))
    for k in ("came", "spend", "cost"):
        for shape in at.selectbox(key=f"op_s_{k}_kind").options:
            at = clean(at.selectbox(key=f"op_s_{k}_kind").select(shape).run())
    at = clean(at.number_input(key="op_s_came_low").set_value(900.0).run())
    assert at.info


@pytest.mark.parametrize("renamed", [False, True])
def test_waiting_lines_shapes_and_dice(monkeypatch, tmp_path, renamed):
    r = np.random.default_rng(2)
    d = pd.DataFrame({"minutes": r.exponential(5, 400), "score": r.normal(50, 5, 400)})
    at = page(SIM, monkeypatch, tmp_path)
    at.session_state["frame"] = d.set_axis(["q1", "q2"], axis=1) if renamed else d
    at = clean(at.run())
    at = clean(at.radio(key="op_s_what").set_value("Waiting lines").run())
    assert abs(float(metrics(at)["Average wait"].split()[0]) - float(metrics(at)["The formula says"].split()[0])) < 1
    for kind in at.selectbox(key="op_s_q_kind").options:
        at = clean(at.selectbox(key="op_s_q_kind").select(kind).run())
    at = clean(at.button(key="btn_opt_day").click().run())
    at = clean(at.slider(key="op_s_q_rate").set_value(120).run())
    assert "line grows all day" in text(at)
    at = clean(at.radio(key="op_s_what").set_value("The shape of the numbers").run())
    at = clean(at.toggle(key="op_s_f_file").set_value(True).run())
    for column, shape in (("minutes", "Long tail"), ("score", "Bell curve")):
        column = {"minutes": "q1", "score": "q2"}[column] if renamed else column
        at = clean(at.selectbox(key="op_s_f_column").select(column).run())
        assert at.selectbox(key=f"op_s_f_kind_{column}").value == shape
    at = clean(at.radio(key="op_s_what").set_value("Dice and chance").run())
    assert metrics(at)["When it does not"] == "120"
