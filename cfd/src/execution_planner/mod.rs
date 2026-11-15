
pub mod execution_plan;
pub mod execution_graph;
pub mod builder;

#[cfg(test)]
mod test {
    use crate::{execution_planner::builder::GraphBuilder, maths::datatypes::vector_field::VectorField};



    #[test]
    fn test_simple_expression() {
        let v = VectorField::new("Velocity");

        let div = v.div();
        let grad = div.grad();

        let v_equ = v.ddt().equals(&grad);

        let mut graph_builder = GraphBuilder::new();
        let execution_plan = graph_builder.compile(&[],
            &[
                &v_equ
            ]
        );

        graph_builder.print_graph();
        execution_plan.to_dot("../logs/test/test_simple_expression_exec_plan.dot");
        std::process::Command::new("dot")
            .args([
                "-Tsvg",
                "../logs/test/test_simple_expression_exec_plan.dot",
                "-o",
                "../logs/test/test_simple_expression_exec_plan.svg",
            ])
            .status()
            .expect("Failed to execute Graphviz");
    }
}