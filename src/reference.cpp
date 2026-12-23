#include <cmath>
#include <cstdint>
#include <memory>
#include "s10_policy_runner.hpp"

// Simulation-only bridge. No ROS, transports or physical device entrypoints.
static std::unique_ptr<S10PolicyRunner> controller;

extern "C" int fresh() noexcept {
    try {
        if (!controller) {
            controller = std::make_unique<S10PolicyRunner>("s10_policy", "/lab/src/S10_sdk_deploy/policy/policy.onnx");
        }
        controller->OnEnter();
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int evaluate(const double* xyz, const double* position, const double* velocity,
                         const double* sensors, double* action) noexcept {
    if (!controller) return -1;
    try {
        types::RobotBasicState state;
        types::UserCommand goal{};
        const Eigen::Quaternionf q(sensors[0], sensors[1], sensors[2], sensors[3]);
        state.base_rot_mat = q.toRotationMatrix();
        for (int axis=0;axis<3;++axis) {
            state.base_omega(axis) = sensors[7+axis];
        }
        for (int j=0;j<16;++j) {
            state.joint_pos[j] = position[j+7];
            state.joint_vel[j] = velocity[j+6];
        }
        // Accept input in physical units at the policy boundary.
        goal.forward_vel_scale=xyz[0]/1.5;
        goal.side_vel_scale=xyz[1]/0.5;
        goal.turnning_vel_scale=xyz[2]/0.6;
        const auto result=controller->getRobotAction(state, goal).ConvertToMat();
        if (!result.allFinite() || result.rows()!=16 || result.cols()!=5) return -3;
        for (int i=0;i<5;++i) for (int j=0;j<16;++j) action[16*i+j]=result(j,i);
        return 0;
    } catch (...) {
        return -2;
    }
}
