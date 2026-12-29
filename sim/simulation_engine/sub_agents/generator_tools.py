import json
from copy import deepcopy
from math import isfinite


class GeneratorToolError(ValueError):
    """Expected validation or serialization failure for a Generator tool."""

# TOOLS FOR TRACKING
class Generator_tool_box_trackers:
    """Stateful, unbounded, single-caller tracking tools for one Generator."""

    CORRUPT_VALUES = "could not be gathered"
    UNAVAILABLE_TREND = "could not be calculated"

    def __init__(self):
        self.long_horizon_latest = None
        self.short_horizon_latest = None
        self.mid_horizon_latest = None

        # Full ordered observation history; intentionally unbounded.
        self.raw_values_horizon = []

        # Latest free-form snapshot only; intentionally size-unbounded.
        self.raw_values_snapshot = []

    ########## tools and helpers for trend tracking and snapshots

    def _validate_DP_assignment(self, DP_assignment):
        if type(DP_assignment) is not int or DP_assignment < 1:
            raise GeneratorToolError(
                "DP_assignment must be a positive integer"
            )

    def _validate_json_compatible(self, value, label):
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError, OverflowError) as error:
            raise GeneratorToolError(
                f"{label} must be JSON-compatible: {error}"
            ) from error

    def assemble_json(self, to_assemble, DP_assignment):
        assembled_json = {
            "DP_assignment": DP_assignment,
            "tracking_data": to_assemble,
        }

        self._validate_json_compatible(
            assembled_json,
            "Tracking result",
        )

        return json.dumps(assembled_json, allow_nan=False)

    def _validate_horizon_values(self, request_value):
        if type(request_value) is not dict or not request_value:
            raise GeneratorToolError(
                "Trend tracking request_value must be a non-empty dictionary"
            )

        for variable, value in request_value.items():
            if type(variable) is not str or not variable:
                raise GeneratorToolError(
                    "Trend tracking variable names must be non-empty strings"
                )

            if type(value) not in (int, float):
                raise GeneratorToolError(
                    f"Trend tracking value for {variable!r} must be a JSON-native number"
                )

            if type(value) is float and not isfinite(value):
                raise GeneratorToolError(
                    f"Trend tracking value for {variable!r} must be finite"
                )

    def _expected_horizon_variables(self, raw_values_horizon):
        for raw_value in raw_values_horizon:
            if isinstance(raw_value["values"], dict):
                return set(raw_value["values"])

        return None

    def _next_observation_record(
        self,
        raw_values_horizon,
        DP_assignment,
        values,
    ):
        if raw_values_horizon:
            last_record = raw_values_horizon[-1]
            last_DP_assignment = last_record["decision_point"]

            if DP_assignment < last_DP_assignment:
                raise GeneratorToolError(
                    "DP_assignment cannot be older than the latest tracked Decision Point"
                )

            if DP_assignment == last_DP_assignment:
                observation = last_record["observation"] + 1
            else:
                observation = 1
        else:
            observation = 1

        return {
            "decision_point": DP_assignment,
            "observation": observation,
            "DP_assignment": f"DP{DP_assignment}_{observation}",
            "values": values,
        }

    def _resolve_horizon_DP(self, raw_values_horizon, DP_index):
        number_of_DPS = len(raw_values_horizon)
        DP_index = DP_index % number_of_DPS
        selected_DP = raw_values_horizon[DP_index]

        if isinstance(selected_DP["values"], dict):
            return deepcopy(selected_DP)

        before_DP = None
        after_DP = None

        for index in range(DP_index - 1, -1, -1):
            possible_DP = raw_values_horizon[index]
            if isinstance(possible_DP["values"], dict):
                before_DP = possible_DP
                break

        for index in range(DP_index + 1, number_of_DPS):
            possible_DP = raw_values_horizon[index]
            if isinstance(possible_DP["values"], dict):
                after_DP = possible_DP
                break

        if before_DP is None or after_DP is None:
            return None

        if set(before_DP["values"]) != set(after_DP["values"]):
            return None

        averaged_values = {}

        for variable, before_value in before_DP["values"].items():
            after_value = after_DP["values"][variable]
            averaged_values[variable] = (
                before_value / 2 + after_value / 2
            )

        return {
            "decision_point": selected_DP["decision_point"],
            "observation": selected_DP["observation"],
            "DP_assignment": selected_DP["DP_assignment"],
            "values": averaged_values,
        }

    def _raw_chain_result(
        self,
        raw_values_horizon,
        beginning_DP,
        last_DP,
    ):
        cleaned_raw_chain = json.loads(
            json.dumps(raw_values_horizon, allow_nan=False)
        )

        return {
            "beginning_decision_point": beginning_DP["DP_assignment"],
            "last_decision_point": last_DP["DP_assignment"],
            "values": self.UNAVAILABLE_TREND,
            "raw_values_horizon": cleaned_raw_chain,
        }

    def _calculate_horizon(
        self,
        raw_values_horizon,
        beginning_index,
        last_index,
    ):
        beginning_raw_DP = raw_values_horizon[beginning_index]
        last_raw_DP = raw_values_horizon[last_index]

        beginning_DP = self._resolve_horizon_DP(
            raw_values_horizon,
            beginning_index,
        )
        last_DP = self._resolve_horizon_DP(
            raw_values_horizon,
            last_index,
        )

        if beginning_DP is None or last_DP is None:
            return self._raw_chain_result(
                raw_values_horizon,
                beginning_raw_DP,
                last_raw_DP,
            )

        beginning_values = beginning_DP["values"]
        last_values = last_DP["values"]

        if set(beginning_values) != set(last_values):
            return self._raw_chain_result(
                raw_values_horizon,
                beginning_raw_DP,
                last_raw_DP,
            )

        trend_values = {}

        for variable, last_value in last_values.items():
            beginning_value = beginning_values[variable]
            difference = last_value - beginning_value

            if difference > 0:
                trend_values[variable] = "increased"
            elif difference < 0:
                trend_values[variable] = "decreased"
            else:
                trend_values[variable] = "has not changed"

        return {
            "beginning_decision_point": beginning_DP["DP_assignment"],
            "last_decision_point": last_DP["DP_assignment"],
            "values": trend_values,
        }

    def _calculate_all_horizons(self, raw_values_horizon):
        horizon_data = {
            "long_horizon": None,
            "mid_horizon": None,
            "short_horizon": None,
        }

        number_of_DPS = len(raw_values_horizon)

        if number_of_DPS >= 2:
            horizon_data["long_horizon"] = self._calculate_horizon(
                raw_values_horizon,
                0,
                -1,
            )
            horizon_data["short_horizon"] = self._calculate_horizon(
                raw_values_horizon,
                -2,
                -1,
            )

        if number_of_DPS >= 3:
            if number_of_DPS % 2 == 0:
                mid_index = number_of_DPS // 2 - 1
            else:
                mid_index = number_of_DPS // 2

            horizon_data["mid_horizon"] = self._calculate_horizon(
                raw_values_horizon,
                mid_index,
                -1,
            )

        return horizon_data

    def _store_horizon_data(self, horizon_data):
        self.long_horizon_latest = deepcopy(
            horizon_data["long_horizon"]
        )
        self.mid_horizon_latest = deepcopy(
            horizon_data["mid_horizon"]
        )
        self.short_horizon_latest = deepcopy(
            horizon_data["short_horizon"]
        )

    def _current_horizon_data(self):
        return {
            "long_horizon": deepcopy(self.long_horizon_latest),
            "mid_horizon": deepcopy(self.mid_horizon_latest),
            "short_horizon": deepcopy(self.short_horizon_latest),
        }

    def calculate_long_horizon(self):
        if len(self.raw_values_horizon) < 2:
            raise GeneratorToolError(
                "Long-horizon calculation requires at least two observations"
            )

        self.long_horizon_latest = self._calculate_horizon(
            self.raw_values_horizon,
            0,
            -1,
        )

        return deepcopy(self.long_horizon_latest)

    def calculate_short_horizon(self):
        if len(self.raw_values_horizon) < 2:
            raise GeneratorToolError(
                "Short-horizon calculation requires at least two observations"
            )

        self.short_horizon_latest = self._calculate_horizon(
            self.raw_values_horizon,
            -2,
            -1,
        )

        return deepcopy(self.short_horizon_latest)

    def calculate_mid_horizon(self):
        number_of_DPS = len(self.raw_values_horizon)

        if number_of_DPS < 3:
            raise GeneratorToolError(
                "Mid-horizon calculation requires at least three observations"
            )

        if number_of_DPS % 2 == 0:
            mid_index = number_of_DPS // 2 - 1
        else:
            mid_index = number_of_DPS // 2

        self.mid_horizon_latest = self._calculate_horizon(
            self.raw_values_horizon,
            mid_index,
            -1,
        )

        return deepcopy(self.mid_horizon_latest)

    def trend_track(self, request_type, DP_assignment=None, request_value=None):
        if request_type == "set":
            self._validate_DP_assignment(DP_assignment)

            expected_variables = self._expected_horizon_variables(
                self.raw_values_horizon
            )

            try:
                self._validate_horizon_values(request_value)

                if (
                    expected_variables is not None
                    and set(request_value) != expected_variables
                ):
                    raise GeneratorToolError(
                        "Trend variables do not match the established variables"
                    )

                values = deepcopy(request_value)
            except GeneratorToolError:
                values = self.CORRUPT_VALUES

            candidate_history = deepcopy(self.raw_values_horizon)
            candidate_history.append(
                self._next_observation_record(
                    candidate_history,
                    DP_assignment,
                    values,
                )
            )

            horizon_data = self._calculate_all_horizons(
                candidate_history
            )

            self._validate_json_compatible(
                {
                    "raw_values_horizon": candidate_history,
                    "horizon_data": horizon_data,
                },
                "Trend tracking state",
            )

            self.raw_values_horizon = candidate_history
            self._store_horizon_data(horizon_data)

            return deepcopy(horizon_data)

        if request_type == "get":
            return self._current_horizon_data()

        raise GeneratorToolError(
            "Trend tracking request_type must be 'set' or 'get'"
        )

    def snapshot(self, request_type, DP_assignment=None, request_value=None):
        if request_type == "set":
            self._validate_DP_assignment(DP_assignment)

            if (
                self.raw_values_snapshot
                and DP_assignment
                < self.raw_values_snapshot[-1]["DP_assignment"]
            ):
                raise GeneratorToolError(
                    "DP_assignment cannot be older than the latest snapshot Decision Point"
                )

            if request_value is None:
                raise GeneratorToolError(
                    "request_value is required when setting a snapshot"
                )

            self._validate_json_compatible(
                request_value,
                "Snapshot request_value",
            )

            raw_value = {
                "DP_assignment": DP_assignment,
                "values": deepcopy(request_value),
            }

            self._validate_json_compatible(
                raw_value,
                "Snapshot state",
            )

            self.raw_values_snapshot = [raw_value]

            return deepcopy(raw_value)

        if request_type == "get":
            if not self.raw_values_snapshot:
                return None

            return deepcopy(self.raw_values_snapshot[-1])

        raise GeneratorToolError(
            "Snapshot request_type must be 'set' or 'get'"
        )

    def tool_to_route(
        self,
        internal_tool_type,
        request_type,
        DP_assignment=None,
        request_value=None,
    ):
        try:
            self._validate_DP_assignment(DP_assignment)

            if internal_tool_type == "trend_track":
                result_raw = self.trend_track(
                    request_type,
                    DP_assignment,
                    request_value,
                )
            elif internal_tool_type == "snap":
                result_raw = self.snapshot(
                    request_type,
                    DP_assignment,
                    request_value,
                )
            else:
                raise GeneratorToolError(
                    "No tool found - disregard this text in your decision making process"
                )

            return self.assemble_json(result_raw, DP_assignment)

        except GeneratorToolError as error:
            safe_DP_assignment = (
                DP_assignment
                if type(DP_assignment) is int and DP_assignment > 0
                else None
            )
            error_result = {
                "error": str(error),
                "internal_tool_type": (
                    internal_tool_type
                    if isinstance(internal_tool_type, str)
                    else repr(internal_tool_type)
                ),
                "request_type": (
                    request_type
                    if isinstance(request_type, str)
                    else repr(request_type)
                ),
            }

            return self.assemble_json(
                error_result,
                safe_DP_assignment,
            )


# Stable public import used by the Generator runtime and tests.
Generator_tool_box = Generator_tool_box_trackers
